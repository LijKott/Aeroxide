//! The Llama-family decoder (Llama 2/3.x, Mistral, Qwen2/2.5, Qwen3), one module at a time.
//!
//! Each function takes the weights of one module, as streamed from its own file, and runs it.
//! The math follows transformers' `modeling_llama.py`, `modeling_qwen2.py` and
//! `modeling_qwen3.py` in float32: RMSNorm in float32, rotate-half RoPE, grouped-query attention
//! with a causal mask, and a SiLU-gated MLP.

use std::collections::HashMap;

use candle_core::{D, DType, Device, Tensor};

use crate::config::Config;
use crate::error::{Error, Result};

/// The tensors of one module, keyed by their name without the module prefix.
pub struct Weights {
    pub module: String,
    pub tensors: HashMap<String, Tensor>,
}

impl Weights {
    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| Error::Checkpoint {
            path: self.module.clone().into(),
            message: format!("missing tensor `{}{name}`", self.module),
        })
    }

    pub fn opt(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    pub fn bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .sum()
    }
}

/// `LlamaRMSNorm`: `w * (x / sqrt(mean(x^2) + eps))`, computed in float32.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = x.broadcast_div(&(var + eps)?.sqrt()?)?;
    Ok(normed.to_dtype(dtype)?.broadcast_mul(w)?)
}

fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let y = x.broadcast_matmul(&w.t()?)?;
    Ok(match b {
        Some(b) => y.broadcast_add(b)?,
        None => y,
    })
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

    pub fn tables(&self, start: usize, len: usize, dtype: DType, dev: &Device) -> Result<(Tensor, Tensor)> {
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
fn causal_mask(q_len: usize, past: usize, window: Option<usize>, dtype: DType, dev: &Device) -> Result<Tensor> {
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
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    cache: &mut KvCache,
) -> Result<Tensor> {
    let (b, t, _) = x.dims3()?;
    let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
    let eps = cfg.rms_norm_eps;

    let h = rms_norm(x, w.get("input_layernorm.weight")?, eps)?;
    let q = linear(&h, w.get("self_attn.q_proj.weight")?, w.opt("self_attn.q_proj.bias"))?;
    let k = linear(&h, w.get("self_attn.k_proj.weight")?, w.opt("self_attn.k_proj.bias"))?;
    let v = linear(&h, w.get("self_attn.v_proj.weight")?, w.opt("self_attn.v_proj.bias"))?;
    let mut q = q.reshape((b, t, nh, hd))?;
    let mut k = k.reshape((b, t, nkv, hd))?;
    if let Some(qn) = w.opt("self_attn.q_norm.weight") {
        q = rms_norm(&q, qn, eps)?;
    }
    if let Some(kn) = w.opt("self_attn.k_norm.weight") {
        k = rms_norm(&k, kn, eps)?;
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
    let mask = causal_mask(t, past, cfg.sliding_window, scores.dtype(), x.device())?;
    let scores = scores.broadcast_add(&mask)?;
    let probs = candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(q.dtype())?;
    let attn = probs.matmul(&v.contiguous()?)?;
    let attn = attn.transpose(1, 2)?.reshape((b, t, nh * hd))?;
    let o = linear(&attn, w.get("self_attn.o_proj.weight")?, w.opt("self_attn.o_proj.bias"))?;
    let x = (x + o)?;

    let h = rms_norm(&x, w.get("post_attention_layernorm.weight")?, eps)?;
    let gate = linear(&h, w.get("mlp.gate_proj.weight")?, None)?;
    let up = linear(&h, w.get("mlp.up_proj.weight")?, None)?;
    let mlp = linear(&(candle_nn::ops::silu(&gate)? * up)?, w.get("mlp.down_proj.weight")?, None)?;
    Ok((x + mlp)?)
}

/// `embed_tokens`: ids -> `(1, seq, hidden)`.
pub fn embed(w: &Weights, ids: &[u32]) -> Result<Tensor> {
    let table = w.get("weight")?;
    let idx = Tensor::new(ids, table.device())?;
    Ok(table.index_select(&idx, 0)?.unsqueeze(0)?)
}

/// `lm_head` (or the tied embedding table): hidden -> logits.
pub fn lm_head(w: &Weights, x: &Tensor) -> Result<Tensor> {
    linear(x, w.get("weight")?, None)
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
