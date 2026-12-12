//! The Llama-family decoder (Llama 2/3.x, Mistral, Qwen2/2.5, Qwen3), one module at a time.
//!
//! Each function takes the weights of one module, as streamed from its own file, and runs it.
//! The math follows transformers' `modeling_llama.py`, `modeling_qwen2.py` and
//! `modeling_qwen3.py` in float32: RMSNorm in float32, rotate-half RoPE, grouped-query attention
//! with a causal mask, and a SiLU-gated MLP.

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::{D, DType, Device, Tensor};
use memmap2::Mmap;

use crate::config::{Activation, Config};
use crate::error::{Error, Result};
use crate::kernels::{self, RawDtype};

/// From this many tokens in one pass, widening a matrix and calling GEMM beats the row kernel.
const GEMM_MIN_TOKENS: usize = 8;

/// A weight matrix left in the memory-mapped file: `bytes[start..end]` of the module's map.
#[derive(Clone, Debug)]
pub struct RawTensor {
    pub dtype: RawDtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// The tensors of one module, keyed by their name without the module prefix. On the CPU the
/// weight matrices stay in the mapped file (`raw`) and are read by the kernels; everything else
/// is decoded into candle tensors.
pub struct Weights {
    pub module: String,
    pub tensors: HashMap<String, Tensor>,
    pub raw: HashMap<String, RawTensor>,
    pub map: Option<Arc<Mmap>>,
}

impl Weights {
    fn missing(&self, name: &str) -> Error {
        Error::Checkpoint {
            path: self.module.clone().into(),
            message: format!("missing tensor `{}{name}`", self.module),
        }
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| self.missing(name))
    }

    pub fn opt(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    fn raw(&self, name: &str) -> Option<(&RawTensor, &[u8])> {
        let r = self.raw.get(name)?;
        let map = self.map.as_ref()?;
        Some((r, &map[r.start..r.end]))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name) || self.raw.contains_key(name)
    }

    pub fn bytes(&self) -> usize {
        let decoded: usize = self
            .tensors
            .values()
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .sum();
        decoded + self.raw.values().map(|r| r.end - r.start).sum::<usize>()
    }

    /// `x @ W^T (+ b)` for the weight `name` of shape `(out, in)`.
    pub fn linear(&self, name: &str, x: &Tensor, bias: Option<&str>) -> Result<Tensor> {
        let y = if let Some((r, bytes)) = self.raw(name) {
            let (n, k) = (r.shape[0], r.shape[1]);
            let dims = x.dims().to_vec();
            let t = x.elem_count() / k;
            if t >= GEMM_MIN_TOKENS {
                // Many tokens at once (the prompt): widen the matrix once and use a real GEMM.
                let wf = kernels::decode_matrix(bytes, r.dtype, n, k);
                let wt = Tensor::from_vec(wf, (n, k), x.device())?;
                let y = x.to_dtype(DType::F32)?.broadcast_matmul(&wt.t()?)?;
                return Ok(match bias {
                    Some(b) => y.to_dtype(x.dtype())?.broadcast_add(self.get(b)?)?,
                    None => y.to_dtype(x.dtype())?,
                });
            }
            let xs: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let y = kernels::matmul_wt(&xs, t, k, bytes, r.dtype, n);
            let mut out_dims = dims;
            *out_dims.last_mut().ok_or_else(|| self.missing(name))? = n;
            Tensor::from_vec(y, out_dims, x.device())?.to_dtype(x.dtype())?
        } else {
            x.broadcast_matmul(&self.get(name)?.t()?)?
        };
        Ok(match bias {
            Some(b) => y.broadcast_add(self.get(b)?)?,
            None => y,
        })
    }

    /// Every tensor name the module holds, without its prefix.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors
            .keys()
            .chain(self.raw.keys())
            .map(String::as_str)
    }
}

/// The tensors a decoder layer of `cfg` has, without the layer prefix.
pub fn layer_tensor_names(cfg: &Config) -> Vec<String> {
    let mut names = vec![
        "input_layernorm.weight".to_string(),
        "post_attention_layernorm.weight".to_string(),
    ];
    for p in ["q", "k", "v", "o"] {
        names.push(format!("self_attn.{p}_proj.weight"));
        if cfg.attention_bias || (cfg.qkv_bias && p != "o") {
            names.push(format!("self_attn.{p}_proj.bias"));
        }
    }
    for p in ["gate", "up", "down"] {
        names.push(format!("mlp.{p}_proj.weight"));
        if cfg.mlp_bias {
            names.push(format!("mlp.{p}_proj.bias"));
        }
    }
    if cfg.qk_norm {
        names.push("self_attn.q_norm.weight".to_string());
        names.push("self_attn.k_norm.weight".to_string());
    }
    names
}

/// Fail when a layer file lacks a tensor the architecture needs or holds one it does not use:
/// either means the checkpoint is not the architecture its config names.
pub fn check_layer(w: &Weights, cfg: &Config) -> Result<()> {
    let expected = layer_tensor_names(cfg);
    if let Some(missing) = expected.iter().find(|n| !w.has(n)) {
        return Err(w.missing(missing));
    }
    // Old Llama checkpoints carry the rotary buffer, which transformers recomputes and ignores.
    if let Some(extra) = w
        .names()
        .find(|n| !expected.iter().any(|e| e == n) && !n.ends_with("rotary_emb.inv_freq"))
    {
        return Err(Error::Checkpoint {
            path: w.module.clone().into(),
            message: format!(
                "unexpected tensor `{}{extra}` for a {} layer",
                w.module, cfg.model_type
            ),
        });
    }
    Ok(())
}

fn activation(x: &Tensor, act: Activation) -> Result<Tensor> {
    Ok(match act {
        Activation::Silu => candle_nn::ops::silu(x)?,
        Activation::Gelu => x.gelu_erf()?,
        Activation::GeluTanh => x.gelu()?,
        Activation::Relu => x.relu()?,
    })
}

/// `LlamaRMSNorm`: `w * (x / sqrt(mean(x^2) + eps))`, computed in float32.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = x.broadcast_div(&(var + eps)?.sqrt()?)?;
    Ok(normed.to_dtype(dtype)?.broadcast_mul(w)?)
}

/// cos/sin tables for positions `start..start+len`, each `(len, head_dim)` like transformers.
pub struct Rope {
    inv_freq: Vec<f32>,
}

impl Rope {
    pub fn new(cfg: &Config) -> Self {
        Self {
            inv_freq: cfg.inv_freq(),
        }
    }

    pub fn tables(
        &self,
        start: usize,
        len: usize,
        dtype: DType,
        dev: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let mut cos = Vec::with_capacity(len * half);
        let mut sin = Vec::with_capacity(len * half);
        for p in start..start + len {
            for &f in &self.inv_freq {
                let a = p as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        let cos = Tensor::from_vec(cos, (len, half), dev)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin, (len, half), dev)?.to_dtype(dtype)?;
        Ok((cos, sin))
    }
}

/// The key/value cache of one decoder layer: `(batch, kv_heads, positions, head_dim)`.
#[derive(Default)]
pub struct KvCache {
    pub k: Option<Tensor>,
    pub v: Option<Tensor>,
}

impl KvCache {
    pub fn len(&self) -> usize {
        self.k.as_ref().map_or(0, |k| k.dim(2).unwrap_or(0))
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn append(&mut self, k: Tensor, v: Tensor) -> Result<(Tensor, Tensor)> {
        let (k, v) = match (self.k.take(), self.v.take()) {
            (Some(pk), Some(pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            _ => (k, v),
        };
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        Ok((k, v))
    }
}

fn repeat_kv(x: Tensor, groups: usize) -> Result<Tensor> {
    if groups == 1 {
        return Ok(x);
    }
    let (b, h, t, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .expand((b, h, groups, t, d))?
        .reshape((b, h * groups, t, d))?)
}

/// The additive causal mask for `q_len` new positions after `past` cached ones.
fn causal_mask(
    q_len: usize,
    past: usize,
    window: Option<usize>,
    dtype: DType,
    dev: &Device,
) -> Result<Tensor> {
    let kv_len = past + q_len;
    let mut m = vec![0f32; q_len * kv_len];
    for i in 0..q_len {
        let qpos = past + i;
        for j in 0..kv_len {
            let future = j > qpos;
            let outside = window.is_some_and(|w| qpos >= w && j <= qpos - w);
            if future || outside {
                m[i * kv_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Tensor::from_vec(m, (q_len, kv_len), dev)?.to_dtype(dtype)?)
}

/// One decoder layer. `x` is `(batch, seq, hidden)`.
pub fn decoder_layer(
    w: &Weights,
    cfg: &Config,
    index: usize,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    cache: &mut KvCache,
) -> Result<Tensor> {
    let (b, t, _) = x.dims3()?;
    let (nh, nkv, hd) = (
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    );
    let eps = cfg.rms_norm_eps;
    check_layer(w, cfg)?;
    let qkv_bias = |p: &'static str| -> Option<&'static str> {
        (cfg.attention_bias || cfg.qkv_bias).then_some(p)
    };
    let mlp_bias = |p: &'static str| cfg.mlp_bias.then_some(p);

    let h = rms_norm(x, w.get("input_layernorm.weight")?, eps)?;
    let q = w.linear(
        "self_attn.q_proj.weight",
        &h,
        qkv_bias("self_attn.q_proj.bias"),
    )?;
    let k = w.linear(
        "self_attn.k_proj.weight",
        &h,
        qkv_bias("self_attn.k_proj.bias"),
    )?;
    let v = w.linear(
        "self_attn.v_proj.weight",
        &h,
        qkv_bias("self_attn.v_proj.bias"),
    )?;
    let mut q = q.reshape((b, t, nh, hd))?;
    let mut k = k.reshape((b, t, nkv, hd))?;
    if cfg.qk_norm {
        q = rms_norm(&q, w.get("self_attn.q_norm.weight")?, eps)?;
        k = rms_norm(&k, w.get("self_attn.k_norm.weight")?, eps)?;
    }
    let q = q.transpose(1, 2)?.contiguous()?;
    let k = k.transpose(1, 2)?.contiguous()?;
    let v = v.reshape((b, t, nkv, hd))?.transpose(1, 2)?.contiguous()?;
    let q = candle_nn::rotary_emb::rope(&q, cos, sin)?;
    let k = candle_nn::rotary_emb::rope(&k, cos, sin)?;

    let past = cache.len();
    let (k, v) = cache.append(k, v)?;
    let k = repeat_kv(k, nh / nkv)?;
    let v = repeat_kv(v, nh / nkv)?;

    let scale = 1.0 / (hd as f64).sqrt();
    let scores = (q.matmul(&k.t()?.contiguous()?)? * scale)?;
    let window = cfg.layer_windows.get(index).copied().flatten();
    let mask = causal_mask(t, past, window, scores.dtype(), x.device())?;
    let scores = scores.broadcast_add(&mask)?;
    let probs =
        candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(q.dtype())?;
    let attn = probs.matmul(&v.contiguous()?)?;
    let attn = attn.transpose(1, 2)?.reshape((b, t, nh * hd))?;
    let o_bias = cfg.attention_bias.then_some("self_attn.o_proj.bias");
    let o = w.linear("self_attn.o_proj.weight", &attn, o_bias)?;
    let x = (x + o)?;

    let h = rms_norm(&x, w.get("post_attention_layernorm.weight")?, eps)?;
    let gate = w.linear("mlp.gate_proj.weight", &h, mlp_bias("mlp.gate_proj.bias"))?;
    let up = w.linear("mlp.up_proj.weight", &h, mlp_bias("mlp.up_proj.bias"))?;
    let act = activation(&gate, cfg.hidden_act)?;
    let mlp = w.linear(
        "mlp.down_proj.weight",
        &(act * up)?,
        mlp_bias("mlp.down_proj.bias"),
    )?;
    Ok((x + mlp)?)
}

/// `embed_tokens`: ids -> `(1, seq, hidden)`.
pub fn embed(w: &Weights, ids: &[u32], dtype: DType, dev: &Device) -> Result<Tensor> {
    if let Some((r, bytes)) = w.raw("weight") {
        let k = r.shape[1];
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= r.shape[0]) {
            return Err(Error::Index(format!(
                "token id {bad} is out of the vocabulary"
            )));
        }
        let rows = kernels::gather_rows(bytes, r.dtype, k, ids);
        return Ok(Tensor::from_vec(rows, (1, ids.len(), k), dev)?.to_dtype(dtype)?);
    }
    let table = w.get("weight")?;
    let idx = Tensor::new(ids, table.device())?;
    Ok(table.index_select(&idx, 0)?.unsqueeze(0)?)
}

/// `lm_head` (or the tied embedding table): hidden -> logits.
pub fn lm_head(w: &Weights, x: &Tensor) -> Result<Tensor> {
    w.linear("weight", x, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_is_causal_and_windowed() {
        let m = causal_mask(2, 1, None, DType::F32, &Device::Cpu).unwrap();
        let m: Vec<Vec<f32>> = m.to_vec2().unwrap();
        assert_eq!(m[0], [0.0, 0.0, f32::NEG_INFINITY]);
        assert_eq!(m[1], [0.0, 0.0, 0.0]);
        let w = causal_mask(1, 3, Some(2), DType::F32, &Device::Cpu).unwrap();
        let w: Vec<Vec<f32>> = w.to_vec2().unwrap();
        assert_eq!(w[0], [f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, 0.0]);
    }

    #[test]
    fn rms_norm_matches_definition() {
        let x = Tensor::new(&[[3.0f32, 4.0]], &Device::Cpu).unwrap();
        let w = Tensor::new(&[1.0f32, 2.0], &Device::Cpu).unwrap();
        let y: Vec<Vec<f32>> = rms_norm(&x, &w, 0.0).unwrap().to_vec2().unwrap();
        let r = (12.5f32).sqrt();
        assert!((y[0][0] - 3.0 / r).abs() < 1e-6 && (y[0][1] - 8.0 / r).abs() < 1e-6);
    }
}
