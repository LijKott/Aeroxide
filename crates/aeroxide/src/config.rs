//! The parts of a Hugging Face `config.json` the Llama-family decoder reads, with the defaults
//! transformers' configuration classes give each model type.

use std::path::Path;

use serde_json::Value;

use crate::error::{Error, IoContext, Result};

/// RoPE frequency scaling. Other transformers types (yarn, dynamic, longrope) are refused.
#[derive(Clone, Debug, PartialEq)]
pub enum RopeScaling {
    Default,
    Linear {
        factor: f64,
    },
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: f64,
    },
}

/// The MLP activation (`hidden_act`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    /// `gelu`: the exact, erf-based GELU.
    Gelu,
    /// `gelu_new`, `gelu_pytorch_tanh`, `gelu_fast`: the tanh approximation.
    GeluTanh,
    Relu,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,
    pub hidden_act: Activation,
    pub tie_word_embeddings: bool,
    /// The sliding window of each decoder layer; `None` is full attention.
    pub layer_windows: Vec<Option<usize>>,
    /// Bias on q/k/v/o projections.
    pub attention_bias: bool,
    /// Bias on q/k/v only (Qwen2).
    pub qkv_bias: bool,
    pub mlp_bias: bool,
    /// Per-head RMSNorm on queries and keys (Qwen3).
    pub qk_norm: bool,
    pub torch_dtype: Option<String>,
}

/// Architectures whose decoder layer this crate implements.
pub const SUPPORTED: &[&str] = &["llama", "mistral", "qwen2", "qwen3"];

/// A key of the config, or of its `text_config`; `Some(Null)` when present but null.
fn raw<'a>(v: &'a Value, text: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    v.get(key).or_else(|| text.and_then(|t| t.get(key)))
}

fn get<'a>(v: &'a Value, text: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    raw(v, text, key).filter(|x| !x.is_null())
}

fn key_error(key: &str) -> Error {
    Error::Value(format!(
        "KeyError: '{key}' missing from the rope scaling of config.json"
    ))
}

fn rope_scaling(r: Option<&Value>) -> Result<RopeScaling> {
    let Some(r) = r.filter(|r| !r.is_null()) else {
        return Ok(RopeScaling::Default);
    };
    let kind = r
        .get("rope_type")
        .or_else(|| r.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("default");
    let f = |k: &str| r.get(k).and_then(Value::as_f64).ok_or_else(|| key_error(k));
    if let Some(p) = r.get("partial_rotary_factor").and_then(Value::as_f64)
        && p != 1.0
    {
        return Err(Error::Unsupported(format!("partial_rotary_factor {p}")));
    }
    match kind {
        "default" => Ok(RopeScaling::Default),
        "linear" => Ok(RopeScaling::Linear {
            factor: f("factor")?,
        }),
        "llama3" => Ok(RopeScaling::Llama3 {
            factor: f("factor")?,
            low_freq_factor: f("low_freq_factor")?,
            high_freq_factor: f("high_freq_factor")?,
            original_max_position_embeddings: f("original_max_position_embeddings")?,
        }),
        other => Err(Error::Unsupported(format!(
            "rope scaling type `{other}`: Aeroxide supports default, linear and llama3"
        ))),
    }
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read(path).at(path)?;
        let v: Value = serde_json::from_slice(&text)?;
        Self::from_value(&v)
    }

    pub fn from_value(v: &Value) -> Result<Self> {
        let text = v.get("text_config");
        let num = |key: &str| {
            get(v, text, key)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
        };
        let float = |key: &str| get(v, text, key).and_then(Value::as_f64);
        let flag = |key: &str, default: bool| {
            get(v, text, key)
                .and_then(Value::as_bool)
                .unwrap_or(default)
        };
        let need =
            |key: &str| num(key).ok_or_else(|| Error::Value(format!("config.json has no `{key}`")));
        let model_type = get(v, text, "model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if !SUPPORTED.contains(&model_type.as_str()) {
            return Err(Error::Unsupported(format!(
                "model_type `{model_type}`: Aeroxide runs {} today",
                SUPPORTED.join(", ")
            )));
        }
        let mt = model_type.as_str();
        let hidden_size = need("hidden_size")?;
        let num_attention_heads = need("num_attention_heads")?;
        let num_hidden_layers = need("num_hidden_layers")?;

        // transformers 5 keeps `rope_theta` inside `rope_parameters`; older configs at the top.
        let rope_params = get(v, text, "rope_parameters").or_else(|| get(v, text, "rope_scaling"));
        let rope_scaling = rope_scaling(rope_params)?;
        let rope_theta = float("rope_theta")
            .or_else(|| {
                rope_params
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(Value::as_f64)
            })
            .unwrap_or(10000.0);

        let hidden_act = match get(v, text, "hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("silu")
        {
            "silu" | "swish" => Activation::Silu,
            "gelu" => Activation::Gelu,
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            other => return Err(Error::Unsupported(format!("hidden_act `{other}`"))),
        };

        // Sliding windows, per transformers' configuration classes.
        let layer_windows: Vec<Option<usize>> = match mt {
            "mistral" => {
                let w = match raw(v, text, "sliding_window") {
                    None => Some(4096),
                    Some(x) => x.as_u64().map(|n| n as usize),
                };
                vec![w; num_hidden_layers]
            }
            "qwen2" | "qwen3" => {
                let window = if flag("use_sliding_window", false) {
                    match raw(v, text, "sliding_window") {
                        None => Some(4096),
                        Some(x) => x.as_u64().map(|n| n as usize),
                    }
                } else {
                    None
                };
                let types: Option<Vec<String>> = get(v, text, "layer_types")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|s| s.as_str().map(str::to_string))
                            .collect()
                    });
                let max_window_layers = num("max_window_layers").unwrap_or(28);
                (0..num_hidden_layers)
                    .map(|i| {
                        let sliding = match &types {
                            Some(t) => t.get(i).is_some_and(|s| s == "sliding_attention"),
                            None => window.is_some() && i >= max_window_layers,
                        };
                        if sliding { window } else { None }
                    })
                    .collect()
            }
            _ => vec![None; num_hidden_layers],
        };

        let default_head_dim = if mt == "qwen3" {
            128
        } else {
            hidden_size / num_attention_heads
        };
        let dtype = get(v, text, "torch_dtype")
            .or_else(|| get(v, text, "dtype"))
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok(Self {
            vocab_size: need("vocab_size")?,
            hidden_size,
            intermediate_size: need("intermediate_size")?,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: num("num_key_value_heads").unwrap_or(num_attention_heads),
            head_dim: num("head_dim").unwrap_or(default_head_dim),
            rms_norm_eps: float("rms_norm_eps").unwrap_or(1e-6),
            rope_theta,
            rope_scaling,
            hidden_act,
            tie_word_embeddings: flag("tie_word_embeddings", false),
            layer_windows,
            attention_bias: matches!(mt, "llama" | "qwen3") && flag("attention_bias", false),
            qkv_bias: mt == "qwen2",
            mlp_bias: mt == "llama" && flag("mlp_bias", false),
            qk_norm: mt == "qwen3",
            torch_dtype: dtype,
            model_type,
        })
    }

    /// Rotary inverse frequencies, as transformers computes them in float32.
    pub fn inv_freq(&self) -> Vec<f32> {
        let dim = self.head_dim;
        let mut inv: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / (self.rope_theta as f32).powf(i as f32 / dim as f32))
            .collect();
        match self.rope_scaling {
            RopeScaling::Default => {}
            RopeScaling::Linear { factor } => inv.iter_mut().for_each(|f| *f /= factor as f32),
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                let (factor, low, high, old) = (
                    factor as f32,
                    low_freq_factor as f32,
                    high_freq_factor as f32,
                    original_max_position_embeddings as f32,
                );
                let (low_wl, high_wl) = (old / low, old / high);
                for f in &mut inv {
                    let wl = 2.0 * std::f32::consts::PI / *f;
                    let scaled = if wl > low_wl { *f / factor } else { *f };
                    let smooth = (old / wl - low) / (high - low);
                    let smoothed = (1.0 - smooth) * scaled / factor + smooth * scaled;
                    // transformers: `~(wavelen < high_wl) * ~(wavelen > low_wl)`; wl is never NaN.
                    let medium = wl >= high_wl && wl <= low_wl;
                    *f = if medium { smoothed } else { scaled };
                }
            }
        }
        inv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base(model_type: &str) -> Value {
        json!({"model_type": model_type, "vocab_size":10,"hidden_size":8,"intermediate_size":16,
               "num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1})
    }

    #[test]
    fn qwen2_windows_follow_use_sliding_window_and_max_window_layers() {
        let mut v = base("qwen2");
        v["sliding_window"] = json!(64);
        assert_eq!(Config::from_value(&v).unwrap().layer_windows, [None; 4]);
        v["use_sliding_window"] = json!(true);
        v["max_window_layers"] = json!(2);
        let c = Config::from_value(&v).unwrap();
        assert_eq!(c.layer_windows, [None, None, Some(64), Some(64)]);
        assert!(c.qkv_bias && !c.qk_norm);
    }

    #[test]
    fn mistral_defaults_to_4096_and_llama_has_no_window() {
        assert_eq!(
            Config::from_value(&base("mistral")).unwrap().layer_windows,
            [Some(4096); 4]
        );
        let mut v = base("mistral");
        v["sliding_window"] = Value::Null;
        assert_eq!(Config::from_value(&v).unwrap().layer_windows, [None; 4]);
        let mut v = base("llama");
        v["sliding_window"] = json!(8);
        assert_eq!(Config::from_value(&v).unwrap().layer_windows, [None; 4]);
    }

    #[test]
    fn rope_scaling_types() {
        let mut v = base("llama");
        v["rope_scaling"] = json!({"type":"linear","rope_type":"linear","factor":4.0});
        let c = Config::from_value(&v).unwrap();
        let plain = Config::from_value(&base("llama")).unwrap().inv_freq();
        assert_eq!(
            c.inv_freq(),
            plain.iter().map(|f| f / 4.0).collect::<Vec<_>>()
        );
        v["rope_scaling"] = json!({"rope_type":"yarn","factor":4.0});
        assert!(
            Config::from_value(&v)
                .unwrap_err()
                .to_string()
                .contains("yarn")
        );
        v["rope_scaling"] = json!({"rope_type":"llama3","factor":8.0});
        assert!(
            Config::from_value(&v)
                .unwrap_err()
                .to_string()
                .contains("KeyError")
        );
    }

    #[test]
    fn qwen3_head_dim_defaults_to_128_and_activations_are_read() {
        assert_eq!(Config::from_value(&base("qwen3")).unwrap().head_dim, 128);
        let mut v = base("mistral");
        v["hidden_act"] = json!("gelu");
        assert_eq!(Config::from_value(&v).unwrap().hidden_act, Activation::Gelu);
        v["hidden_act"] = json!("xielu");
        assert!(Config::from_value(&v).is_err());
        assert!(Config::from_value(&json!({"model_type":"chatglm"})).is_err());
    }
}
