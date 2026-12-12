//! Streamed LoRA training: the port of AirLLM's `AirLLMLoRA` (`airllm_lora.py`).
//!
//! Frozen weights stay on disk and stream one layer at a time, as in inference; only the LoRA
//! matrices and their AdamW state live in memory. A step runs the layers forward keeping each
//! layer's input, computes the loss through the norm and head in chunks of tokens, then walks back
//! from the last layer: it loads the layer again, recomputes it with gradients enabled, and turns
//! the gradient of its output into gradients of its LoRA matrices and of its input, exactly the
//! recompute that AirLLM's `_StreamedModule.backward` does. Dropout is 0, so the recompute equals
//! the forward.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{D, DType, Device, Tensor, Var};
use indexmap::IndexMap;
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::config::{MlpNames, Qkv};
use crate::engine::Aeroxide;
use crate::error::{Error, IoContext, Result};
use crate::model::{self, KvCache, Lora, Weights};

/// AirLLM's `DEFAULT_LORA_TARGETS` that exist in the architectures Aeroxide runs.
pub const DEFAULT_TARGETS: &[&str] = &[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

#[derive(Clone, Debug)]
pub struct LoraOptions {
    pub r: usize,
    pub alpha: f64,
    /// Last components of the linears to adapt (`q_proj`, `W_pack`, `wqkv`, ...).
    pub targets: Vec<String>,
    pub lr: f64,
    pub weight_decay: f64,
    pub seed: u64,
    /// Tokens per chunk of the loss (the head's logits of one chunk are in memory at once).
    pub ce_chunk: usize,
}

impl Default for LoraOptions {
    fn default() -> Self {
        Self {
            r: 16,
            alpha: 32.0,
            targets: DEFAULT_TARGETS.iter().map(|s| s.to_string()).collect(),
            lr: 1e-4,
            weight_decay: 0.0,
            seed: 0,
            ce_chunk: 64,
        }
    }
}

/// A trained matrix and its AdamW moments.
struct Param {
    var: Var,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Param {
    fn new(t: Tensor) -> Result<Self> {
        let n = t.elem_count();
        Ok(Self {
            var: Var::from_tensor(&t)?,
            m: vec![0.0; n],
            v: vec![0.0; n],
        })
    }
}

/// `torch.optim.AdamW` (non-foreach path), one tensor.
fn adamw(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, step: i32) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let bc1 = 1.0 - b1.powi(step);
    let bc2 = 1.0 - b2.powi(step);
    let step_size = lr / bc1;
    let bc2_sqrt = bc2.sqrt();
    for i in 0..p.len() {
        p[i] *= 1.0 - lr * wd;
        // exp_avg.lerp_(grad, 1 - beta1)
        m[i] += (1.0 - b1) * (g[i] - m[i]);
        v[i] = v[i] * b2 + (1.0 - b2) * g[i] * g[i];
        let denom = v[i].sqrt() / bc2_sqrt + eps;
        p[i] -= step_size * m[i] / denom;
    }
}

/// The linears of a layer that get an adapter: base name -> (in, out).
fn targets_of(
    w: &Weights,
    cfg: &crate::config::Config,
    targets: &[String],
) -> Result<IndexMap<String, (usize, usize)>> {
    let l = &cfg.layout;
    let mut names: Vec<&String> = match &l.qkv {
        Qkv::Separate { q, k, v } => vec![q, k, v],
        Qkv::Fused(n) | Qkv::Grouped(n) => vec![n],
    };
    names.push(&l.o);
    match &l.mlp {
        MlpNames::Separate { gate, up, down } => names.extend([gate, up, down]),
        MlpNames::FusedGateUp { gate_up, down } => names.extend([gate_up, down]),
    }
    let mut out = IndexMap::new();
    for n in names {
        let last = n.rsplit('.').next().unwrap_or(n);
        if !targets.iter().any(|t| t == last) {
            continue;
        }
        let wn = format!("{n}.weight");
        let shape = match w.raw.get(&wn) {
            Some(r) => r.shape.clone(),
            None => w.get(&wn)?.dims().to_vec(),
        };
        out.insert(n.clone(), (shape[1], shape[0]));
    }
    Ok(out)
}

/// One labelled example: `labels[i]` is -100 where the token is not learned.
#[derive(Clone, Debug)]
pub struct Example {
    pub ids: Vec<u32>,
    pub labels: Vec<i64>,
}

pub struct Trainer {
    pub model: Aeroxide,
    pub opts: LoraOptions,
    /// Per decoder layer: base name -> (A, B).
    params: Vec<IndexMap<String, (Param, Param)>>,
    step: i32,
}

impl Trainer {
    /// Adapters on every target linear of every layer: `A` Kaiming-uniform (`a = sqrt(5)`, the
    /// bound `1 / sqrt(in)`), `B` zeros, as AirLLM's `LoRALinear` initializes them.
    pub fn new(model: Aeroxide, opts: LoraOptions) -> Result<Self> {
        if model.config.moe.is_some() || model.config.mla.is_some() {
            return Err(Error::Unsupported(
                "LoRA training of MoE or MLA models".into(),
            ));
        }
        if opts.r == 0 {
            return Err(Error::Value(format!(
                "LoRA rank must be >= 1, got {}",
                opts.r
            )));
        }
        let mut rng = StdRng::seed_from_u64(opts.seed);
        let mut params = Vec::new();
        for i in 0..model.config.num_hidden_layers {
            let w = model.load_layer(i)?;
            let mut layer = IndexMap::new();
            for (name, (inp, out)) in targets_of(&w, &model.config, &opts.targets)? {
                let bound = 1.0 / (inp as f64).sqrt();
                let a: Vec<f32> = (0..opts.r * inp)
                    .map(|_| rng.random_range(-bound..bound) as f32)
                    .collect();
                let a = Tensor::from_vec(a, (opts.r, inp), &Device::Cpu)?;
                let b = Tensor::zeros((out, opts.r), DType::F32, &Device::Cpu)?;
                layer.insert(name, (Param::new(a)?, Param::new(b)?));
            }
            params.push(layer);
        }
        if params.iter().all(IndexMap::is_empty) {
            return Err(Error::Value(format!(
                "no linear matches the LoRA targets {:?}",
                opts.targets
            )));
        }
        Ok(Self {
            model,
            opts,
            params,
            step: 0,
        })
    }

    fn key(&self, layer: usize, name: &str, which: &str) -> String {
        format!(
            "{}.{layer}.{name}.lora_{which}",
            self.model.config.module_names.layer_prefix
        )
    }

    fn lora_of(&self, layer: usize) -> HashMap<String, Lora> {
        let scaling = self.opts.alpha / self.opts.r as f64;
        self.params[layer]
            .iter()
            .map(|(n, (a, b))| {
                (
                    n.clone(),
                    Lora {
                        a: a.var.as_tensor().clone(),
                        b: b.var.as_tensor().clone(),
                        scaling,
                    },
                )
            })
            .collect()
    }

    /// The adapter as named tensors, AirLLM's `lora_state_dict` names (`...q_proj.lora_A`).
    pub fn adapter(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (i, layer) in self.params.iter().enumerate() {
            for (n, (a, b)) in layer {
                out.push((self.key(i, n, "A"), a.var.as_tensor().clone()));
                out.push((self.key(i, n, "B"), b.var.as_tensor().clone()));
            }
        }
        out
    }

    pub fn save_adapter(&self, path: &Path) -> Result<()> {
        let tensors: HashMap<String, Tensor> = self.adapter().into_iter().collect();
        candle_core::safetensors::save(&tensors, path)?;
        Ok(())
    }

    /// Start from an adapter saved earlier (or written by another tool with the same names).
    pub fn load_adapter(&mut self, path: &Path) -> Result<()> {
        let t = candle_core::safetensors::load(path, &Device::Cpu)?;
        for i in 0..self.params.len() {
            let names: Vec<String> = self.params[i].keys().cloned().collect();
            for n in names {
                for which in ["A", "B"] {
                    let key = self.key(i, &n, which);
                    let v = t.get(&key).ok_or_else(|| {
                        Error::Value(format!("{key} is not in {}", path.display()))
                    })?;
                    let (a, b) = &self.params[i][&n];
                    let p = if which == "A" { a } else { b };
                    if v.dims() != p.var.dims() {
                        return Err(Error::Value(format!(
                            "{key}: shape {:?}, expected {:?}",
                            v.dims(),
                            p.var.dims()
                        )));
                    }
                    p.var.set(&v.to_dtype(DType::F32)?)?;
                }
            }
        }
        Ok(())
    }

    /// One SFT step on one example; returns the mean loss over its learned tokens.
    pub fn train_step(&mut self, ex: &Example) -> Result<f32> {
        let t = ex.ids.len();
        if t < 2 || ex.labels.len() != t {
            return Err(Error::Value(
                "an example needs at least 2 tokens and one label per token".into(),
            ));
        }
        let cfg = self.model.config.clone();
        let dev = Device::Cpu;
        let (cos, sin) = self.model.rope_tables(0, t)?;

        // Forward: keep the input of every layer.
        let embed = self
            .model
            .load_named(&format!("{}.", cfg.module_names.embed))?;
        let mut h = model::embed(&embed, &ex.ids, DType::F32, &dev)?;
        drop(embed);
        let mut inputs = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let mut w = self.model.load_layer(i)?;
            w.lora = self.lora_of(i);
            inputs.push(h.clone());
            h = model::decoder_layer(&w, &cfg, i, &h, &cos, &sin, &mut KvCache::default())?;
        }

        // Loss: position p predicts labels[p + 1]; -100 is not learned.
        let targets: Vec<i64> = ex.labels[1..].to_vec();
        let count = targets.iter().filter(|&&y| y != -100).count();
        if count == 0 {
            return Err(Error::Value("every label of the example is -100".into()));
        }
        let norm = self
            .model
            .load_named(&format!("{}.", cfg.module_names.norm))?;
        let head = self.model.load_head()?;
        let head_w = head.dense("weight")?;
        let head_w = if cfg.norm_head {
            let n = head_w.sqr()?.sum_keepdim(1)?.sqrt()?.maximum(1e-12)?;
            head_w.broadcast_div(&n)?
        } else {
            head_w
        };
        let h_var = Var::from_tensor(&h)?;
        let mut grad_h = Tensor::zeros(h.dims(), DType::F32, &dev)?;
        let mut loss_sum = 0f64;
        let chunk = self.opts.ce_chunk.max(1);
        for s in (0..t - 1).step_by(chunk) {
            let len = chunk.min(t - 1 - s);
            let labels: Vec<i64> = targets[s..s + len].to_vec();
            if labels.iter().all(|&y| y == -100) {
                continue;
            }
            let x = h_var.as_tensor().narrow(1, s, len)?;
            let x = model::rms_norm(&x, norm.get("weight")?, cfg.rms_norm_eps)?;
            let logits = x.squeeze(0)?.matmul(&head_w.t()?)?;
            let logp = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
            let idx: Vec<u32> = labels
                .iter()
                .map(|&y| if y < 0 { 0 } else { y as u32 })
                .collect();
            let mask: Vec<f32> = labels
                .iter()
                .map(|&y| if y == -100 { 0.0 } else { 1.0 })
                .collect();
            let picked = logp
                .gather(&Tensor::new(idx, &dev)?.unsqueeze(1)?, 1)?
                .squeeze(1)?;
            let nll = (picked.neg()? * Tensor::new(mask, &dev)?)?.sum_all()?;
            loss_sum += f64::from(nll.to_scalar::<f32>()?);
            let part = (nll / count as f64)?;
            let grads = part.backward()?;
            if let Some(g) = grads.get(h_var.as_tensor()) {
                grad_h = (grad_h + g)?;
            }
        }
        drop((norm, head));

        // Backward through the layers, last first, recomputing each one.
        let mut g = grad_h;
        let mut grads: Vec<HashMap<String, (Tensor, Tensor)>> =
            vec![HashMap::new(); cfg.num_hidden_layers];
        for i in (0..cfg.num_hidden_layers).rev() {
            let mut w = self.model.load_layer(i)?;
            w.train = true;
            w.lora = self.lora_of(i);
            let x = Var::from_tensor(&inputs[i])?;
            let out = model::decoder_layer(
                &w,
                &cfg,
                i,
                x.as_tensor(),
                &cos,
                &sin,
                &mut KvCache::default(),
            )?;
            let s = (out * &g)?.sum_all()?;
            let gs = s.backward()?;
            for (n, (a, b)) in &self.params[i] {
                let ga = gs
                    .get(a.var.as_tensor())
                    .cloned()
                    .unwrap_or(a.var.zeros_like()?);
                let gb = gs
                    .get(b.var.as_tensor())
                    .cloned()
                    .unwrap_or(b.var.zeros_like()?);
                grads[i].insert(n.clone(), (ga, gb));
            }
            g = gs.get(x.as_tensor()).cloned().unwrap_or(x.zeros_like()?);
        }

        // AdamW.
        self.step += 1;
        let (lr, wd) = (self.opts.lr as f32, self.opts.weight_decay as f32);
        for (i, layer) in self.params.iter_mut().enumerate() {
            for (n, (a, b)) in layer.iter_mut() {
                let (ga, gb) = &grads[i][n];
                for (p, gr) in [(a, ga), (b, gb)] {
                    let dims = p.var.dims().to_vec();
                    let mut vals: Vec<f32> = p.var.flatten_all()?.to_vec1()?;
                    let gv: Vec<f32> = gr.flatten_all()?.to_vec1()?;
                    adamw(&mut vals, &gv, &mut p.m, &mut p.v, lr, wd, self.step);
                    p.var.set(&Tensor::from_vec(vals, dims, &dev)?)?;
                }
            }
        }
        Ok((loss_sum / count as f64) as f32)
    }
}

/// AirLLM's `record_from_obj`: `text`, `prompt`/`completion` (and their aliases) or `messages`.
/// Returns the text and the prefix whose tokens are not learned.
pub fn record_from_value(obj: &serde_json::Value) -> Result<(String, Option<String>)> {
    use serde_json::Value;
    let s = |k: &str| obj.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    if let Some(text) = obj.as_str() {
        let t = text.trim();
        if t.is_empty() {
            return Err(Error::Value("empty string example".into()));
        }
        return Ok((t.to_string(), None));
    }
    if !obj.is_object() {
        return Err(Error::Value("expected a JSON object or string".into()));
    }
    if !s("text").is_empty() {
        return Ok((s("text"), None));
    }
    let prompt = [s("prompt"), s("instruction")]
        .into_iter()
        .find(|x| !x.is_empty())
        .unwrap_or_default();
    let extra = s("input");
    let completion = [s("completion"), s("output"), s("response")]
        .into_iter()
        .find(|x| !x.is_empty())
        .unwrap_or_default();
    if !prompt.is_empty() || !completion.is_empty() {
        let parts: Vec<String> = [prompt.trim(), extra.trim()]
            .iter()
            .filter(|p| !p.is_empty())
            .map(|p| p.to_string())
            .collect();
        let prefix = parts.join("\n");
        let text = if !prefix.is_empty() && !completion.is_empty() {
            let sep = if prefix.ends_with('\n') || prefix.ends_with(' ') {
                ""
            } else {
                "\n"
            };
            format!("{prefix}{sep}{completion}")
        } else if prefix.is_empty() {
            completion.clone()
        } else {
            prefix.clone()
        };
        if text.trim().is_empty() {
            return Err(Error::Value("prompt/completion example is empty".into()));
        }
        return Ok((text, (!prefix.is_empty()).then_some(prefix)));
    }
    if let Some(msgs) = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
    {
        let mut lines = Vec::new();
        let mut last_assistant = None;
        for m in msgs {
            let role = m
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user")
                .trim()
                .to_string();
            let content = m
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if content.is_empty() {
                continue;
            }
            lines.push(format!("{role}: {content}"));
            if role == "assistant" {
                last_assistant = Some(content);
            }
        }
        if lines.is_empty() {
            return Err(Error::Value("messages example is empty".into()));
        }
        let text = lines.join("\n");
        let prefix = last_assistant
            .filter(|a| text.ends_with(a.as_str()))
            .map(|a| text[..text.len() - a.len()].to_string());
        return Ok((text, prefix));
    }
    Err(Error::Value(
        "each example needs `text`, or `prompt`/`completion`, or `instruction`/`output`, or `messages`".into(),
    ))
}

/// AirLLM's `load_records`: `.jsonl` (one object per line, `#` comments), `.json` (a list, or
/// `{"data"|"examples"|"rows": [...]}`), `.txt` (blank-line-separated blocks).
pub fn load_records(path: &Path) -> Result<Vec<(String, Option<String>)>> {
    let text = std::fs::read_to_string(path).at(path)?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let mut out = Vec::new();
    if ext == "txt" {
        for b in text.split("\n\n").map(str::trim).filter(|b| !b.is_empty()) {
            out.push((b.to_string(), None));
        }
    } else if ext == "json" {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let items = match &v {
            serde_json::Value::Array(a) => a.clone(),
            serde_json::Value::Object(o) => ["data", "examples", "rows"]
                .iter()
                .find_map(|k| o.get(*k).and_then(|x| x.as_array()).cloned())
                .unwrap_or_else(|| vec![v.clone()]),
            _ => {
                return Err(Error::Value(
                    "JSON file must be an object, a list, or {\"data\": [...]}".into(),
                ));
            }
        };
        for (i, o) in items.iter().enumerate() {
            out.push(
                record_from_value(o)
                    .map_err(|e| Error::Value(format!("{}:{i}: {e}", path.display())))?,
            );
        }
    } else {
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(line).map_err(|e| {
                Error::Value(format!("{}:{}: invalid JSON ({e})", path.display(), i + 1))
            })?;
            out.push(
                record_from_value(&v)
                    .map_err(|e| Error::Value(format!("{}:{}: {e}", path.display(), i + 1)))?,
            );
        }
    }
    if out.is_empty() {
        return Err(Error::Value(format!("no examples in {}", path.display())));
    }
    Ok(out)
}

/// AirLLM's `encode_record`: tokens (truncated to `seq_len`), with the prefix's tokens not learned.
pub fn encode_record(
    model: &Aeroxide,
    text: &str,
    prefix: Option<&str>,
    seq_len: usize,
) -> Result<Example> {
    let mut ids = model.encode(text)?;
    ids.truncate(seq_len);
    let mut labels: Vec<i64> = ids.iter().map(|&i| i64::from(i)).collect();
    if let Some(p) = prefix.filter(|p| !p.is_empty()) {
        let plen = model
            .encode(p)?
            .len()
            .min(seq_len)
            .min(ids.len().saturating_sub(1));
        labels[..plen].iter_mut().for_each(|l| *l = -100);
    }
    Ok(Example { ids, labels })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn adamw_matches_torch_first_step() {
        // torch.optim.AdamW([p], lr=0.1, weight_decay=0.01), one step with grad 0.5 from p=1:
        // p = 1 * (1 - 0.001) - 0.1 * 1 = 0.899
        let mut p = [1.0f32];
        let (mut m, mut v) = ([0.0f32], [0.0f32]);
        adamw(&mut p, &[0.5], &mut m, &mut v, 0.1, 0.01, 1);
        assert!((p[0] - 0.899).abs() < 1e-6, "{}", p[0]);
    }

    #[test]
    fn records_follow_airllm() {
        let (t, p) = record_from_value(&json!({"prompt": "Q?", "completion": "A."})).unwrap();
        assert_eq!((t.as_str(), p.as_deref()), ("Q?\nA.", Some("Q?")));
        let (t, p) = record_from_value(&json!({"messages": [
            {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}))
        .unwrap();
        assert_eq!(
            (t.as_str(), p.as_deref()),
            ("user: hi\nassistant: hello", Some("user: hi\nassistant: "))
        );
        assert!(record_from_value(&json!({"foo": 1})).is_err());
    }
}
