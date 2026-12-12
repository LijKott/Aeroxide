//! The parts of a Hugging Face `config.json` the Llama-family decoder reads.

use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::error::{Error, IoContext, Result};

#[derive(Clone, Debug, Deserialize)]
pub struct RopeScaling {
    #[serde(alias = "type")]
    pub rope_type: Option<String>,
    pub factor: Option<f64>,
    pub low_freq_factor: Option<f64>,
    pub high_freq_factor: Option<f64>,
    pub original_max_position_embeddings: Option<usize>,
    pub rope_theta: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: Option<RopeScaling>,
    pub tie_word_embeddings: bool,
    pub sliding_window: Option<usize>,
    pub max_position_embeddings: usize,
    pub torch_dtype: Option<String>,
}

/// Architectures whose decoder layer this crate implements.
pub const SUPPORTED: &[&str] = &["llama", "mistral", "qwen2", "qwen3"];

fn get<'a>(v: &'a Value, text: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    v.get(key)
        .filter(|x| !x.is_null())
        .or_else(|| text.and_then(|t| t.get(key)).filter(|x| !x.is_null()))
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read(path).at(path)?;
        let v: Value = serde_json::from_slice(&text)?;
        Self::from_value(&v)
    }

    pub fn from_value(v: &Value) -> Result<Self> {
        let text = v.get("text_config");
        let num = |key: &str| get(v, text, key).and_then(Value::as_u64).map(|n| n as usize);
        let float = |key: &str| get(v, text, key).and_then(Value::as_f64);
        let need = |key: &str| {
            num(key).ok_or_else(|| Error::Value(format!("config.json has no `{key}`")))
        };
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
        let hidden_size = need("hidden_size")?;
        let num_attention_heads = need("num_attention_heads")?;
        let rope_params = get(v, text, "rope_parameters").or_else(|| get(v, text, "rope_scaling"));
        let rope_scaling: Option<RopeScaling> = rope_params
            .map(|r| serde_json::from_value(r.clone()))
            .transpose()?;
        let rope_theta = float("rope_theta")
            .or_else(|| rope_scaling.as_ref().and_then(|r| r.rope_theta))
            .unwrap_or(10000.0);
        let dtype = get(v, text, "torch_dtype")
            .or_else(|| get(v, text, "dtype"))
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok(Self {
            architectures: get(v, text, "architectures")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
            vocab_size: need("vocab_size")?,
            hidden_size,
            intermediate_size: need("intermediate_size")?,
            num_hidden_layers: need("num_hidden_layers")?,
            num_attention_heads,
            num_key_value_heads: num("num_key_value_heads").unwrap_or(num_attention_heads),
            head_dim: num("head_dim").unwrap_or(hidden_size / num_attention_heads),
            rms_norm_eps: float("rms_norm_eps").unwrap_or(1e-6),
            rope_theta,
            rope_scaling,
            tie_word_embeddings: get(v, text, "tie_word_embeddings")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            sliding_window: if get(v, text, "use_sliding_window").and_then(Value::as_bool)
                == Some(false)
            {
                None
            } else {
                num("sliding_window")
            },
            max_position_embeddings: num("max_position_embeddings").unwrap_or(4096),
            torch_dtype: dtype,
            model_type,
        })
    }

    /// Rotary inverse frequencies, as transformers computes them (float32, with llama3 scaling).
    pub fn inv_freq(&self) -> Vec<f32> {
        let dim = self.head_dim;
        let mut inv: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| {
                let exponent = i as f32 / dim as f32;
                1.0 / (self.rope_theta as f32).powf(exponent)
            })
            .collect();
        if let Some(rs) = &self.rope_scaling
            && rs.rope_type.as_deref() == Some("llama3")
        {
            let factor = rs.factor.unwrap_or(8.0) as f32;
            let low = rs.low_freq_factor.unwrap_or(1.0) as f32;
            let high = rs.high_freq_factor.unwrap_or(4.0) as f32;
            let old = rs.original_max_position_embeddings.unwrap_or(8192) as f32;
            let low_wl = old / low;
            let high_wl = old / high;
            for f in &mut inv {
                let wl = 2.0 * std::f32::consts::PI / *f;
                let scaled = if wl > low_wl { *f / factor } else { *f };
                let smooth = (old / wl - low) / (high - low);
                let smoothed = (1.0 - smooth) * scaled / factor + smooth * scaled;
                let medium = !(wl < high_wl) && !(wl > low_wl);
                *f = if medium { smoothed } else { scaled };
            }
        }
        inv
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_qwen2() {
        let v = serde_json::json!({"model_type":"qwen2","vocab_size":10,"hidden_size":8,
            "intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,
            "num_key_value_heads":1,"rms_norm_eps":1e-6,"rope_theta":1000000.0,
            "tie_word_embeddings":true,"sliding_window":32768,"use_sliding_window":false});
        let c = Config::from_value(&v).unwrap();
        assert_eq!(c.head_dim, 4);
        assert_eq!(c.sliding_window, None);
        assert!(c.tie_word_embeddings);
        assert_eq!(c.inv_freq().len(), 2);
    }

    #[test]
    fn refuses_other_architectures() {
        let v = serde_json::json!({"model_type":"chatglm"});
        assert!(Config::from_value(&v).unwrap_err().to_string().contains("chatglm"));
    }
}
