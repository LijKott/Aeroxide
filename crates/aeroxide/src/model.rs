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

use crate::config::{Activation, Config, Mla, MlpNames, Moe, Qkv, RopeStyle, Router, Shared};
use crate::error::{Error, Result};
use crate::kernels::{self, BlockScales, Matrix, Quantized, RawDtype};

/// From this many tokens in one pass, widening a matrix and calling GEMM beats the row kernel.
const GEMM_MIN_TOKENS: usize = 8;

/// A weight matrix left in the memory-mapped file: `bytes[start..end]` of the module's map.
#[derive(Clone, Debug)]
pub struct RawTensor {
    pub dtype: RawDtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
    /// AirLLM 4/8-bit codes: the dequantization of this weight.
    pub quant: Option<QuantMeta>,
}

/// How to dequantize an AirLLM-compressed weight; its absmax is the raw tensor
/// `{name}.{tag}.absmax`.
#[derive(Clone, Debug)]
pub struct QuantMeta {
    pub tag: &'static str,
    pub code: Vec<f32>,
    pub nibbles: bool,
    pub blocksize: usize,
    pub round: crate::quant::Round,
}

/// The tensors of one module, keyed by their name without the module prefix. On the CPU the
/// weight matrices stay in the mapped file (`raw`) and are read by the kernels; everything else
/// is decoded into candle tensors.
#[derive(Clone)]
pub struct Weights {
    pub module: String,
    pub tensors: HashMap<String, Tensor>,
    pub raw: HashMap<String, RawTensor>,
    pub map: Option<Arc<Mmap>>,
    /// `quantization_config.weight_block_size` of an FP8 checkpoint.
    pub fp8_block: Option<[usize; 2]>,
    /// LoRA adapters of this module's linears, by base name (`self_attn.q_proj`).
    pub lora: HashMap<String, Lora>,
    /// Build a graph that gradients can flow through (training): every operation is a plain
    /// differentiable one, and frozen weights are widened into ordinary tensors.
    pub train: bool,
}

/// One LoRA adapter: `y += (x A^T) B^T * scaling`, with `A` `(r, in)` and `B` `(out, r)`.
#[derive(Clone, Debug)]
pub struct Lora {
    pub a: Tensor,
    pub b: Tensor,
    pub scaling: f64,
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

    /// The raw 2-D weight `name`, with its FP8 block scales when it has them.
    fn matrix(&self, name: &str) -> Result<Option<Matrix<'_>>> {
        let Some((r, bytes)) = self.raw(name) else {
            return Ok(None);
        };
        let scales = if r.dtype == RawDtype::F8E4M3 {
            let sname = format!("{name}_scale_inv");
            let (sr, sbytes) = self.raw(&sname).ok_or_else(|| self.missing(&sname))?;
            if sr.dtype != RawDtype::F32 {
                return Err(Error::Unsupported(format!("{sname} is not float32")));
            }
            let block = self.fp8_block.ok_or_else(|| {
                Error::Unsupported(
                    "an FP8 weight without quantization_config.weight_block_size".into(),
                )
            })?;
            Some(BlockScales {
                data: sbytes,
                block,
                cols: sr.shape[1],
            })
        } else {
            None
        };
        let quant = match &r.quant {
            Some(q) => {
                let aname = format!("{name}.{}.absmax", q.tag);
                let (_, absmax) = self.raw(&aname).ok_or_else(|| self.missing(&aname))?;
                Some(Quantized {
                    code: &q.code,
                    nibbles: q.nibbles,
                    absmax,
                    blocksize: q.blocksize,
                    round: q.round,
                })
            }
            None => None,
        };
        Ok(Some(Matrix {
            bytes,
            dtype: r.dtype,
            n: r.shape[0],
            k: r.shape[1],
            scales,
            quant,
        }))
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
        let y = self.base_linear(name, x, bias)?;
        let base = name.strip_suffix(".weight").unwrap_or(name);
        match self.lora.get(base) {
            Some(l) => {
                let delta = x.broadcast_matmul(&l.a.t()?)?.broadcast_matmul(&l.b.t()?)?;
                Ok((y + (delta * l.scaling)?)?)
            }
            None => Ok(y),
        }
    }

    fn base_linear(&self, name: &str, x: &Tensor, bias: Option<&str>) -> Result<Tensor> {
        if self.train
            && let Some(m) = self.matrix(name)?
        {
            let wt = Tensor::from_vec(kernels::decode_matrix(&m), (m.n, m.k), x.device())?;
            let y = x.broadcast_matmul(&wt.t()?)?;
            return Ok(match bias {
                Some(b) => y.broadcast_add(self.get(b)?)?,
                None => y,
            });
        }
        let y = if let Some(m) = self.matrix(name)? {
            let (n, k) = (m.n, m.k);
            let dims = x.dims().to_vec();
            let t = x.elem_count() / k;
            if t >= GEMM_MIN_TOKENS {
                // Many tokens at once (the prompt): widen the matrix once and use a real GEMM.
                let wf = kernels::decode_matrix(&m);
                let wt = Tensor::from_vec(wf, (n, k), x.device())?;
                let y = x.to_dtype(DType::F32)?.broadcast_matmul(&wt.t()?)?;
                return Ok(match bias {
                    Some(b) => y.to_dtype(x.dtype())?.broadcast_add(self.get(b)?)?,
                    None => y.to_dtype(x.dtype())?,
                });
            }
            let xs: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let y = kernels::matmul_wt(&xs, t, &m);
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

    /// The weight `name` as a dense float32 tensor (decoded when it lies raw in the file).
    pub fn dense(&self, name: &str) -> Result<Tensor> {
        match self.matrix(name)? {
            Some(m) => Ok(Tensor::from_vec(
                kernels::decode_matrix(&m),
                (m.n, m.k),
                &Device::Cpu,
            )?),
            None => Ok(self.get(name)?.to_dtype(DType::F32)?),
        }
    }

    /// Every tensor name the module holds, without its prefix.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors
            .keys()
            .chain(self.raw.keys())
            .map(String::as_str)
    }
}

/// The tensors decoder layer `index` of `cfg` has, without the layer prefix.
pub fn layer_tensor_names(cfg: &Config, index: usize) -> Vec<String> {
    let l = &cfg.layout;
    let mut names = vec![
        format!("{}.weight", l.input_norm),
        format!("{}.weight", l.post_attention_norm),
    ];
    if let Some((a, b)) = &l.sandwich {
        names.push(format!("{a}.weight"));
        names.push(format!("{b}.weight"));
    }
    let linear = |names: &mut Vec<String>, n: &str, bias: bool| {
        names.push(format!("{n}.weight"));
        if bias {
            names.push(format!("{n}.bias"));
        }
    };
    match &cfg.mla {
        Some(m) => {
            if m.q_lora_rank.is_some() {
                linear(&mut names, "self_attn.q_a_proj", cfg.attention_bias);
                names.push("self_attn.q_a_layernorm.weight".into());
                linear(&mut names, "self_attn.q_b_proj", false);
            } else {
                linear(&mut names, "self_attn.q_proj", false);
            }
            linear(
                &mut names,
                "self_attn.kv_a_proj_with_mqa",
                cfg.attention_bias,
            );
            names.push("self_attn.kv_a_layernorm.weight".into());
            linear(&mut names, "self_attn.kv_b_proj", false);
            linear(&mut names, "self_attn.o_proj", cfg.attention_bias);
        }
        None => {
            let qkv_bias = cfg.attention_bias || cfg.qkv_bias;
            match &l.qkv {
                Qkv::Separate { q, k, v } => {
                    for n in [q, k, v] {
                        linear(&mut names, n, qkv_bias);
                    }
                }
                Qkv::Fused(n) | Qkv::Grouped(n) => linear(&mut names, n, qkv_bias),
            }
            linear(&mut names, &l.o, cfg.attention_bias);
            if cfg.qk_norm {
                names.push("self_attn.q_norm.weight".into());
                names.push("self_attn.k_norm.weight".into());
            }
        }
    }
    match cfg
        .moe
        .as_ref()
        .filter(|m| m.layers.get(index).copied().unwrap_or(false))
    {
        Some(m) => {
            let b = m.block;
            names.push(format!("{b}.gate.weight"));
            if matches!(m.router, Router::DeepseekV3 { .. }) {
                names.push(format!("{b}.gate.e_score_correction_bias"));
            }
            for e in 0..m.num_experts {
                for p in m.proj {
                    names.push(format!("{b}.experts.{e}.{p}.weight"));
                }
            }
            match m.shared {
                Shared::None => {}
                Shared::Gated => {
                    for p in ["gate", "up", "down"] {
                        names.push(format!("{b}.shared_expert.{p}_proj.weight"));
                    }
                    names.push(format!("{b}.shared_expert_gate.weight"));
                }
                Shared::Plain => {
                    for p in ["gate", "up", "down"] {
                        linear(
                            &mut names,
                            &format!("{b}.shared_experts.{p}_proj"),
                            cfg.mlp_bias,
                        );
                    }
                }
            }
        }
        None => match &l.mlp {
            MlpNames::Separate { gate, up, down } => {
                for n in [gate, up, down] {
                    linear(&mut names, n, cfg.mlp_bias);
                }
            }
            MlpNames::FusedGateUp { gate_up, down } => {
                linear(&mut names, gate_up, cfg.mlp_bias);
                linear(&mut names, down, cfg.mlp_bias);
            }
        },
    }
    names
}

/// Fail when a layer file lacks a tensor the architecture needs or holds one it does not use:
/// either means the checkpoint is not the architecture its config names.
pub fn check_layer(w: &Weights, cfg: &Config, index: usize) -> Result<()> {
    let expected = layer_tensor_names(cfg, index);
    if let Some(missing) = expected.iter().find(|n| !w.has(n)) {
        return Err(w.missing(missing));
    }
    // Old Llama checkpoints carry the rotary buffer, which transformers recomputes and ignores.
    if let Some(extra) = w.names().find(|n| {
        let scale_of_expected = n
            .strip_suffix("_scale_inv")
            .is_some_and(|base| expected.iter().any(|e| e == base));
        let quant_of_expected = [".4bit.", ".8bit."].iter().any(|tag| {
            n.split_once(tag)
                .is_some_and(|(base, _)| expected.iter().any(|e| e == base))
        });
        !expected.iter().any(|e| e == n)
            && !n.ends_with("rotary_emb.inv_freq")
            && !scale_of_expected
            && !quant_of_expected
    }) {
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
    cfg: Config,
}

impl Rope {
    pub fn new(cfg: &Config) -> Self {
        Self { cfg: cfg.clone() }
    }

    pub fn tables(
        &self,
        start: usize,
        len: usize,
        dtype: DType,
        dev: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let inv_freq = self.cfg.inv_freq_for(start + len);
        let scaling = self.cfg.rope_attention_scaling;
        let half = inv_freq.len();
        let mut cos = Vec::with_capacity(len * half);
        let mut sin = Vec::with_capacity(len * half);
        for p in start..start + len {
            for &f in &inv_freq {
                let a = p as f32 * f;
                cos.push(a.cos() * scaling);
                sin.push(a.sin() * scaling);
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

/// RoPE from plain operations, which gradients flow through (`candle_nn`'s fused kernels have none).
fn rotate_differentiable(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    style: RopeStyle,
) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let half = d / 2;
    Ok(match style {
        RopeStyle::Half => {
            let cos = Tensor::cat(&[cos, cos], D::Minus1)?;
            let sin = Tensor::cat(&[sin, sin], D::Minus1)?;
            let x1 = x.narrow(D::Minus1, 0, half)?;
            let x2 = x.narrow(D::Minus1, half, half)?;
            let rotated = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
            (x.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?)?
        }
        RopeStyle::Interleave | RopeStyle::Complex => {
            let mut dims = x.dims().to_vec();
            dims.pop();
            let mut pair = dims.clone();
            pair.extend([half, 2]);
            let xp = x.reshape(pair)?;
            let x0 = xp.narrow(D::Minus1, 0, 1)?.squeeze(D::Minus1)?;
            let x1 = xp.narrow(D::Minus1, 1, 1)?.squeeze(D::Minus1)?;
            let o0 = (x0.broadcast_mul(cos)? - x1.broadcast_mul(sin)?)?;
            let o1 = (x0.broadcast_mul(sin)? + x1.broadcast_mul(cos)?)?;
            let mut out = dims;
            out.push(d);
            Tensor::stack(&[&o0, &o1], D::Minus1)?.reshape(out)?
        }
    })
}

fn rotate(x: &Tensor, cos: &Tensor, sin: &Tensor, style: RopeStyle, train: bool) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let rot = cos.dim(1)? * 2;
    if rot < d {
        // Partial rotary (GLM): rotate the first `rot` dimensions, pass the rest through.
        let r = rotate(&x.narrow(D::Minus1, 0, rot)?, cos, sin, style, train)?;
        return Ok(Tensor::cat(
            &[&r, &x.narrow(D::Minus1, rot, d - rot)?],
            D::Minus1,
        )?);
    }
    if train {
        return rotate_differentiable(x, cos, sin, style);
    }
    let x = x.contiguous()?;
    Ok(match style {
        RopeStyle::Half => candle_nn::rotary_emb::rope(&x, cos, sin)?,
        // Both rotate pairs (2i, 2i+1); V3 lays its output out as [evens, odds], which changes
        // nothing a dot product between equally rotated queries and keys can see.
        RopeStyle::Interleave | RopeStyle::Complex => candle_nn::rotary_emb::rope_i(&x, cos, sin)?,
    })
}

/// `softmax(q k^T * scale + mask) v` over the cached and new positions.
fn attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: &Tensor,
    train: bool,
) -> Result<Tensor> {
    let scores = (q.matmul(&k.t()?.contiguous()?)? * scale)?;
    let scores = scores.broadcast_add(mask)?.to_dtype(DType::F32)?;
    let probs = if train {
        candle_nn::ops::softmax(&scores, D::Minus1)?
    } else {
        candle_nn::ops::softmax_last_dim(&scores)?
    }
    .to_dtype(q.dtype())?;
    Ok(probs.matmul(&v.contiguous()?)?)
}

/// ALiBi slopes of `n` heads (Baichuan's `_get_interleave`).
pub fn alibi_slopes(n: usize) -> Vec<f64> {
    fn power_of_2(n: usize) -> Vec<f64> {
        let start = 2f64.powf(-(2f64.powf(-((n as f64).log2() - 3.0))));
        (0..n).map(|i| start * start.powi(i as i32)).collect()
    }
    if (n as f64).log2().fract() == 0.0 {
        return power_of_2(n);
    }
    let closest = 1usize << (n as f64).log2().floor() as u32;
    let mut s = power_of_2(closest);
    s.extend(
        alibi_slopes(2 * closest)
            .into_iter()
            .step_by(2)
            .take(n - closest),
    );
    s
}

/// The additive mask of Baichuan's ALiBi attention: `slope_h * j` for visible key `j`.
fn alibi_mask(
    heads: usize,
    q_len: usize,
    past: usize,
    dtype: DType,
    dev: &Device,
) -> Result<Tensor> {
    let kv_len = past + q_len;
    let slopes = alibi_slopes(heads);
    let mut m = vec![0f32; heads * q_len * kv_len];
    for (h, slope) in slopes.iter().enumerate() {
        for i in 0..q_len {
            for j in 0..kv_len {
                m[(h * q_len + i) * kv_len + j] = if j > past + i {
                    f32::NEG_INFINITY
                } else {
                    (*slope as f32) * j as f32
                };
            }
        }
    }
    Ok(Tensor::from_vec(m, (1, heads, q_len, kv_len), dev)?.to_dtype(dtype)?)
}

/// Grouped-query attention (Llama, Mistral, Qwen, GLM, InternLM, Baichuan).
fn attention(
    w: &Weights,
    cfg: &Config,
    index: usize,
    h: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    cache: &mut KvCache,
) -> Result<Tensor> {
    let (b, t, _) = h.dims3()?;
    let (nh, nkv, hd) = (
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    );
    let eps = cfg.rms_norm_eps;
    let has_bias = cfg.attention_bias || cfg.qkv_bias;
    let bias = |n: &str| has_bias.then(|| format!("{n}.bias"));
    let lin = |n: &str| w.linear(&format!("{n}.weight"), h, bias(n).as_deref());
    let (q, k, v) = match &cfg.layout.qkv {
        Qkv::Separate { q, k, v } => (lin(q)?, lin(k)?, lin(v)?),
        Qkv::Fused(n) => {
            let all = lin(n)?;
            (
                all.narrow(2, 0, nh * hd)?,
                all.narrow(2, nh * hd, nkv * hd)?,
                all.narrow(2, (nh + nkv) * hd, nkv * hd)?,
            )
        }
        Qkv::Grouped(n) => {
            let g = nh / nkv;
            let all = lin(n)?.reshape((b, t, nkv, g + 2, hd))?;
            (
                all.narrow(3, 0, g)?.reshape((b, t, nh * hd))?,
                all.narrow(3, g, 1)?.reshape((b, t, nkv * hd))?,
                all.narrow(3, g + 1, 1)?.reshape((b, t, nkv * hd))?,
            )
        }
    };
    let mut q = q.reshape((b, t, nh, hd))?;
    let mut k = k.reshape((b, t, nkv, hd))?;
    if cfg.qk_norm {
        q = rms_norm(&q, w.get("self_attn.q_norm.weight")?, eps)?;
        k = rms_norm(&k, w.get("self_attn.k_norm.weight")?, eps)?;
    }
    let (q, k) = if cfg.alibi {
        (
            q.transpose(1, 2)?.contiguous()?,
            k.transpose(1, 2)?.contiguous()?,
        )
    } else {
        (
            rotate(&q.transpose(1, 2)?, cos, sin, cfg.rope_style, w.train)?,
            rotate(&k.transpose(1, 2)?, cos, sin, cfg.rope_style, w.train)?,
        )
    };
    let v = v.reshape((b, t, nkv, hd))?.transpose(1, 2)?.contiguous()?;

    let past = cache.len();
    let (k, v) = cache.append(k, v)?;
    let k = repeat_kv(k, nh / nkv)?;
    let v = repeat_kv(v, nh / nkv)?;
    let mask = if cfg.alibi {
        alibi_mask(nh, t, past, q.dtype(), h.device())?
    } else {
        let window = cfg.layer_windows.get(index).copied().flatten();
        causal_mask(t, past, window, q.dtype(), h.device())?
    };
    let attn = attend(&q, &k, &v, cfg.softmax_scale, &mask, w.train)?;
    let attn = attn.transpose(1, 2)?.reshape((b, t, nh * hd))?;
    let o = &cfg.layout.o;
    let o_bias = cfg.attention_bias.then(|| format!("{o}.bias"));
    w.linear(&format!("{o}.weight"), &attn, o_bias.as_deref())
}

/// DeepSeek's multi-head latent attention. The cache keeps the expanded keys and values.
fn mla_attention(
    w: &Weights,
    cfg: &Config,
    m: &Mla,
    h: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    cache: &mut KvCache,
) -> Result<Tensor> {
    let (b, t, _) = h.dims3()?;
    let nh = cfg.num_attention_heads;
    let (nope, rope, vd) = (m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim);
    let eps = cfg.rms_norm_eps;
    let bias = |p: &'static str| cfg.attention_bias.then_some(p);
    let q = match m.q_lora_rank {
        Some(_) => {
            let qa = w.linear(
                "self_attn.q_a_proj.weight",
                h,
                bias("self_attn.q_a_proj.bias"),
            )?;
            let qa = rms_norm(&qa, w.get("self_attn.q_a_layernorm.weight")?, eps)?;
            w.linear("self_attn.q_b_proj.weight", &qa, None)?
        }
        None => w.linear("self_attn.q_proj.weight", h, None)?,
    };
    let q = q.reshape((b, t, nh, nope + rope))?.transpose(1, 2)?;
    let q_pass = q.narrow(3, 0, nope)?;
    let q_rot = rotate(&q.narrow(3, nope, rope)?, cos, sin, cfg.rope_style, w.train)?;

    let ckv = w.linear(
        "self_attn.kv_a_proj_with_mqa.weight",
        h,
        bias("self_attn.kv_a_proj_with_mqa.bias"),
    )?;
    let kv_nope = rms_norm(
        &ckv.narrow(2, 0, m.kv_lora_rank)?,
        w.get("self_attn.kv_a_layernorm.weight")?,
        eps,
    )?;
    let k_rot = ckv
        .narrow(2, m.kv_lora_rank, rope)?
        .reshape((b, 1, t, rope))?;
    let k_rot = rotate(&k_rot, cos, sin, cfg.rope_style, w.train)?;
    let kv = w.linear("self_attn.kv_b_proj.weight", &kv_nope, None)?;
    let kv = kv.reshape((b, t, nh, nope + vd))?.transpose(1, 2)?;
    let k_nope = kv.narrow(3, 0, nope)?;
    let v = kv.narrow(3, nope, vd)?.contiguous()?;
    let k = Tensor::cat(&[&k_nope, &k_rot.expand((b, nh, t, rope))?], 3)?.contiguous()?;
    let q = Tensor::cat(&[&q_pass, &q_rot], 3)?.contiguous()?;

    let past = cache.len();
    let (k, v) = cache.append(k, v)?;
    let mask = causal_mask(t, past, None, q.dtype(), h.device())?;
    let attn = attend(&q, &k, &v, cfg.softmax_scale, &mask, w.train)?;
    let attn = attn.transpose(1, 2)?.reshape((b, t, nh * vd))?;
    w.linear(
        "self_attn.o_proj.weight",
        &attn,
        bias("self_attn.o_proj.bias"),
    )
}

/// A gated MLP `down(act(gate(x)) * up(x))` whose projections are named `{prefix}.{proj}`.
fn gated_mlp(
    w: &Weights,
    cfg: &Config,
    prefix: &str,
    proj: [&str; 3],
    x: &Tensor,
    bias: bool,
) -> Result<Tensor> {
    let n = |p: &str, s: &str| format!("{prefix}.{p}.{s}");
    let b = |p: &str| bias.then(|| n(p, "bias"));
    let gate = w.linear(&n(proj[0], "weight"), x, b(proj[0]).as_deref())?;
    let up = w.linear(&n(proj[1], "weight"), x, b(proj[1]).as_deref())?;
    let act = activation(&gate, cfg.hidden_act)?;
    w.linear(&n(proj[2], "weight"), &(act * up)?, b(proj[2]).as_deref())
}

/// The dense MLP of a layer, separate or with fused gate and up projections.
fn dense_mlp(w: &Weights, cfg: &Config, h: &Tensor) -> Result<Tensor> {
    let bias = |n: &str| cfg.mlp_bias.then(|| format!("{n}.bias"));
    match &cfg.layout.mlp {
        MlpNames::Separate { gate, up, down } => {
            let g = w.linear(&format!("{gate}.weight"), h, bias(gate).as_deref())?;
            let u = w.linear(&format!("{up}.weight"), h, bias(up).as_deref())?;
            let act = activation(&g, cfg.hidden_act)?;
            w.linear(
                &format!("{down}.weight"),
                &(act * u)?,
                bias(down).as_deref(),
            )
        }
        MlpNames::FusedGateUp { gate_up, down } => {
            let gu = w.linear(&format!("{gate_up}.weight"), h, bias(gate_up).as_deref())?;
            let half = gu.dim(D::Minus1)? / 2;
            let act = activation(&gu.narrow(D::Minus1, 0, half)?, cfg.hidden_act)?;
            let up = gu.narrow(D::Minus1, half, half)?;
            w.linear(
                &format!("{down}.weight"),
                &(act * up)?,
                bias(down).as_deref(),
            )
        }
    }
}

/// Indexes of the `k` largest `scores`, largest first, the lower index first on a tie.
fn top_k(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// The experts and weights one token is routed to.
fn route(router: &Router, logits: &[f32], bias: Option<&[f32]>, top: usize) -> Vec<(usize, f32)> {
    let softmax = |l: &[f32]| -> Vec<f32> {
        let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = l.iter().map(|x| (x - max).exp()).collect();
        let s: f32 = e.iter().sum();
        e.into_iter().map(|x| x / s).collect()
    };
    let n = logits.len();
    match *router {
        Router::Softmax { norm_topk_prob } => {
            let p = softmax(logits);
            let idx = top_k(&p, top);
            let sum: f32 = idx.iter().map(|&i| p[i]).sum();
            idx.into_iter()
                .map(|i| (i, if norm_topk_prob { p[i] / sum } else { p[i] }))
                .collect()
        }
        Router::DeepseekV2 {
            group_limited,
            n_group,
            topk_group,
            scaling,
        } => {
            let mut p = softmax(logits);
            if group_limited {
                let per = n / n_group;
                let group_max: Vec<f32> = (0..n_group)
                    .map(|g| {
                        p[g * per..(g + 1) * per]
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max)
                    })
                    .collect();
                let keep = top_k(&group_max, topk_group);
                for (i, s) in p.iter_mut().enumerate() {
                    if !keep.contains(&(i / per)) {
                        *s = 0.0;
                    }
                }
            }
            top_k(&p, top)
                .into_iter()
                .map(|i| (i, p[i] * scaling))
                .collect()
        }
        Router::DeepseekV3 {
            n_group,
            topk_group,
            norm_topk_prob,
            scaling,
        } => {
            let scores: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
            let mut choice: Vec<f32> = match bias {
                Some(b) => scores.iter().zip(b).map(|(s, b)| s + b).collect(),
                None => scores.clone(),
            };
            let per = n / n_group;
            let group_scores: Vec<f32> = (0..n_group)
                .map(|g| {
                    let best = top_k(&choice[g * per..(g + 1) * per], 2);
                    best.iter().map(|&i| choice[g * per + i]).sum()
                })
                .collect();
            let keep = top_k(&group_scores, topk_group);
            for (i, c) in choice.iter_mut().enumerate() {
                if !keep.contains(&(i / per)) {
                    *c = f32::NEG_INFINITY;
                }
            }
            let idx = top_k(&choice, top);
            let mut weights: Vec<f32> = idx.iter().map(|&i| scores[i]).collect();
            if norm_topk_prob {
                let d: f32 = weights.iter().sum::<f32>() + 1e-20;
                weights.iter_mut().for_each(|x| *x /= d);
            }
            idx.into_iter()
                .zip(weights)
                .map(|(i, x)| (i, x * scaling))
                .collect()
        }
    }
}

/// A mixture-of-experts block: each token runs through its routed experts only, so only those
/// experts' pages are read from the layer file.
fn moe_block(w: &Weights, cfg: &Config, m: &Moe, x: &Tensor) -> Result<Tensor> {
    let (b, t, hidden) = x.dims3()?;
    let flat = x.reshape((b * t, hidden))?;
    let bk = m.block;
    let logits: Vec<Vec<f32>> = w
        .linear(
            &format!("{bk}.gate.weight"),
            &flat.to_dtype(DType::F32)?,
            None,
        )?
        .to_dtype(DType::F32)?
        .to_vec2()?;
    let bias: Option<Vec<f32>> = match m.router {
        Router::DeepseekV3 { .. } => Some(
            w.get(&format!("{bk}.gate.e_score_correction_bias"))?
                .to_dtype(DType::F32)?
                .to_vec1()?,
        ),
        _ => None,
    };
    // Tokens of each expert, with their weight, in token order.
    let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m.num_experts];
    for (tok, l) in logits.iter().enumerate() {
        for (e, wt) in route(&m.router, l, bias.as_deref(), m.top_k) {
            per_expert[e].push((tok, wt));
        }
    }
    let mut out = vec![0f32; b * t * hidden];
    for (e, toks) in per_expert.iter().enumerate() {
        if toks.is_empty() {
            continue;
        }
        let ids = Tensor::new(
            toks.iter().map(|(i, _)| *i as u32).collect::<Vec<_>>(),
            x.device(),
        )?;
        let xs = flat.index_select(&ids, 0)?.unsqueeze(0)?;
        let y = gated_mlp(w, cfg, &format!("{bk}.experts.{e}"), m.proj, &xs, false)?;
        let y: Vec<Vec<f32>> = y.squeeze(0)?.to_dtype(DType::F32)?.to_vec2()?;
        for ((tok, wt), row) in toks.iter().zip(y) {
            let o = &mut out[tok * hidden..(tok + 1) * hidden];
            for (o, v) in o.iter_mut().zip(row) {
                *o += v * wt;
            }
        }
    }
    let mut y = Tensor::from_vec(out, (b, t, hidden), x.device())?.to_dtype(x.dtype())?;
    match m.shared {
        Shared::None => {}
        Shared::Gated => {
            let s = gated_mlp(
                w,
                cfg,
                &format!("{bk}.shared_expert"),
                ["gate_proj", "up_proj", "down_proj"],
                x,
                false,
            )?;
            let g = candle_nn::ops::sigmoid(&w.linear(
                &format!("{bk}.shared_expert_gate.weight"),
                x,
                None,
            )?)?;
            y = (y + s.broadcast_mul(&g)?)?;
        }
        Shared::Plain => {
            let s = gated_mlp(
                w,
                cfg,
                &format!("{bk}.shared_experts"),
                ["gate_proj", "up_proj", "down_proj"],
                x,
                cfg.mlp_bias,
            )?;
            y = (y + s)?;
        }
    }
    Ok(y)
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
    let eps = cfg.rms_norm_eps;
    check_layer(w, cfg, index)?;
    let l = &cfg.layout;
    let norm = |x: &Tensor, n: &str| -> Result<Tensor> {
        rms_norm(x, w.get(&format!("{n}.weight"))?, eps)
    };
    let h = norm(x, &l.input_norm)?;
    let mut o = match &cfg.mla {
        Some(m) => mla_attention(w, cfg, m, &h, cos, sin, cache)?,
        None => attention(w, cfg, index, &h, cos, sin, cache)?,
    };
    if let Some((after_attn, _)) = &l.sandwich {
        o = norm(&o, after_attn)?;
    }
    let x = (x + o)?;
    let h = norm(&x, &l.post_attention_norm)?;
    let moe = cfg
        .moe
        .as_ref()
        .filter(|m| m.layers.get(index).copied().unwrap_or(false));
    let mut mlp = match moe {
        Some(m) => moe_block(w, cfg, m, &h)?,
        None => dense_mlp(w, cfg, &h)?,
    };
    if let Some((_, after_mlp)) = &l.sandwich {
        mlp = norm(&mlp, after_mlp)?;
    }
    Ok((x + mlp)?)
}

/// `embed_tokens`: ids -> `(1, seq, hidden)`.
pub fn embed(w: &Weights, ids: &[u32], dtype: DType, dev: &Device) -> Result<Tensor> {
    if let Some(m) = w.matrix("weight")? {
        let k = m.k;
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= m.n) {
            return Err(Error::Index(format!(
                "token id {bad} is out of the vocabulary"
            )));
        }
        let rows = kernels::gather_rows(&m, ids);
        return Ok(Tensor::from_vec(rows, (1, ids.len(), k), dev)?.to_dtype(dtype)?);
    }
    let table = w.get("weight")?;
    let idx = Tensor::new(ids, table.device())?;
    Ok(table.index_select(&idx, 0)?.unsqueeze(0)?)
}

/// `lm_head` (or the tied embedding table): hidden -> logits.
/// The L2 norm of each row of the head, for Baichuan 2's `NormHead` (`F.normalize`, eps 1e-12).
pub fn head_row_norms(w: &Weights) -> Result<Vec<f32>> {
    match w.matrix("weight")? {
        Some(m) => {
            let mut row = vec![0f32; m.k];
            Ok((0..m.n)
                .map(|i| {
                    m.decode(i, &mut row);
                    row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12)
                })
                .collect())
        }
        None => Ok(w
            .get("weight")?
            .sqr()?
            .sum(1)?
            .sqrt()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|n| n.max(1e-12))
            .collect()),
    }
}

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
