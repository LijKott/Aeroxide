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
    /// Dynamic NTK: past `max_position_embeddings`, the base grows with the sequence length.
    Dynamic {
        factor: f64,
        max_position_embeddings: f64,
    },
    Yarn {
        factor: f64,
        attention_factor: f64,
        beta_fast: f64,
        beta_slow: f64,
        original_max_position_embeddings: f64,
        truncate: bool,
        /// `mscale_all_dim`, which MLA models also fold into the softmax scale.
        mscale_all_dim: f64,
    },
}

/// How the query, key and value projections are stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qkv {
    /// Three matrices, `{base}.weight` each.
    Separate { q: String, k: String, v: String },
    /// One matrix whose rows are all of q, then k, then v (ChatGLM, Baichuan).
    Fused(String),
    /// One matrix grouped by key/value head: per group, its query heads, then its key head, then
    /// its value head (InternLM2's `wqkv`).
    Grouped(String),
}

/// How the gated MLP is stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MlpNames {
    Separate {
        gate: String,
        up: String,
        down: String,
    },
    /// One matrix with the gate rows, then the up rows (GLM `gate_up_proj`, ChatGLM `dense_h_to_4h`).
    FusedGateUp { gate_up: String, down: String },
}

/// Tensor names inside a decoder layer, without `.weight` / `.bias`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub input_norm: String,
    pub post_attention_norm: String,
    pub qkv: Qkv,
    pub o: String,
    pub mlp: MlpNames,
    /// GLM-4's extra norms after attention and after the MLP.
    pub sandwich: Option<(String, String)>,
}

impl Layout {
    fn llama() -> Self {
        Self {
            input_norm: "input_layernorm".into(),
            post_attention_norm: "post_attention_layernorm".into(),
            qkv: Qkv::Separate {
                q: "self_attn.q_proj".into(),
                k: "self_attn.k_proj".into(),
                v: "self_attn.v_proj".into(),
            },
            o: "self_attn.o_proj".into(),
            mlp: MlpNames::Separate {
                gate: "mlp.gate_proj".into(),
                up: "mlp.up_proj".into(),
                down: "mlp.down_proj".into(),
            },
            sandwich: None,
        }
    }
}

/// `yarn_get_mscale`: `0.1 * mscale * ln(scale) + 1` above a scale of 1.
pub fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// How the rotary pairs are laid out in a head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeStyle {
    /// `rotate_half`: dimension `i` pairs with `i + d/2`.
    Half,
    /// DeepSeek-V3 `rope_interleave`: pairs `(2i, 2i+1)`, output as `[rotated evens, rotated odds]`.
    Interleave,
    /// DeepSeek-V2 complex form: pairs `(2i, 2i+1)`, rotated in place.
    Complex,
}

/// Multi-head latent attention (DeepSeek V2/V3).
#[derive(Clone, Debug, PartialEq)]
pub struct Mla {
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
}

/// How a mixture-of-experts layer picks its experts.
#[derive(Clone, Debug, PartialEq)]
pub enum Router {
    /// Softmax over all experts, top-k, optionally renormalized (Mixtral always, Qwen by config).
    Softmax { norm_topk_prob: bool },
    /// DeepSeek-V2: softmax, greedy or group-limited greedy top-k, then scaled.
    DeepseekV2 {
        group_limited: bool,
        n_group: usize,
        topk_group: usize,
        scaling: f32,
    },
    /// DeepSeek-V3: sigmoid plus a correction bias for choosing, groups by their top-2 sum.
    DeepseekV3 {
        n_group: usize,
        topk_group: usize,
        norm_topk_prob: bool,
        scaling: f32,
    },
}

/// The always-on expert next to the routed ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shared {
    None,
    /// Qwen2-MoE: `shared_expert`, scaled by `sigmoid(shared_expert_gate(x))`.
    Gated,
    /// DeepSeek: `shared_experts`, added as is.
    Plain,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Moe {
    pub num_experts: usize,
    pub top_k: usize,
    pub router: Router,
    pub shared: Shared,
    /// Module of the block inside a layer: `block_sparse_moe` (Mixtral) or `mlp`.
    pub block: &'static str,
    /// Names of the gate, up and down projections of an expert.
    pub proj: [&'static str; 3],
    /// Which decoder layers are MoE (the others have a dense MLP).
    pub layers: Vec<bool>,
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
    /// Module names of the checkpoint (embedding, layers, final norm, head).
    pub module_names: crate::plan::LayerNames,
    /// Tensor names inside a decoder layer.
    pub layout: Layout,
    /// Dimensions of each head that RoPE rotates (the first ones); the rest pass through.
    pub rotary_dim: usize,
    /// ALiBi position biases instead of RoPE (Baichuan 13B).
    pub alibi: bool,
    /// Normalize each row of the head before using it (Baichuan 2's `NormHead`).
    pub norm_head: bool,
    /// Multi-head latent attention instead of the standard projections.
    pub mla: Option<Mla>,
    pub moe: Option<Moe>,
    pub rope_style: RopeStyle,
    /// Multiplies cos and sin (YaRN's attention factor; 1 otherwise).
    pub rope_attention_scaling: f32,
    /// The softmax scale of attention.
    pub softmax_scale: f64,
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
    /// Block size of a fine-grained FP8 checkpoint (`quantization_config.weight_block_size`).
    pub fp8_block: Option<[usize; 2]>,
}

/// Architectures whose decoder layer this crate implements.
pub const SUPPORTED: &[&str] = &[
    "llama",
    "glm",
    "glm4",
    "chatglm",
    "baichuan",
    "internlm",
    "internlm2",
    "internlm3",
    "mistral",
    "mixtral",
    "qwen2",
    "qwen2_moe",
    "qwen3",
    "qwen3_moe",
    "deepseek_v2",
    "deepseek_v3",
];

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

fn rope_scaling(r: Option<&Value>, max_position_embeddings: Option<f64>) -> Result<RopeScaling> {
    let Some(r) = r.filter(|r| !r.is_null()) else {
        return Ok(RopeScaling::Default);
    };
    let kind = r
        .get("rope_type")
        .or_else(|| r.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("default");
    let f = |k: &str| r.get(k).and_then(Value::as_f64).ok_or_else(|| key_error(k));
    match kind {
        "default" => Ok(RopeScaling::Default),
        "linear" => Ok(RopeScaling::Linear {
            factor: f("factor")?,
        }),
        "dynamic" => Ok(RopeScaling::Dynamic {
            factor: f("factor")?,
            max_position_embeddings: r
                .get("original_max_position_embeddings")
                .and_then(Value::as_f64)
                .or(max_position_embeddings)
                .ok_or_else(|| key_error("max_position_embeddings"))?,
        }),
        "llama3" => Ok(RopeScaling::Llama3 {
            factor: f("factor")?,
            low_freq_factor: f("low_freq_factor")?,
            high_freq_factor: f("high_freq_factor")?,
            original_max_position_embeddings: f("original_max_position_embeddings")?,
        }),
        "yarn" => {
            let original = f("original_max_position_embeddings")?;
            let factor = match r.get("factor").and_then(Value::as_f64) {
                Some(x) => x,
                None => max_position_embeddings.ok_or_else(|| key_error("factor"))? / original,
            };
            let opt = |k: &str| r.get(k).and_then(Value::as_f64).filter(|x| *x != 0.0);
            let mscale_all_dim = opt("mscale_all_dim").unwrap_or(0.0);
            let attention_factor = match r.get("attention_factor").and_then(Value::as_f64) {
                Some(a) => a,
                None => match (opt("mscale"), opt("mscale_all_dim")) {
                    (Some(m), Some(all)) => {
                        yarn_get_mscale(factor, m) / yarn_get_mscale(factor, all)
                    }
                    _ => yarn_get_mscale(factor, 1.0),
                },
            };
            Ok(RopeScaling::Yarn {
                factor,
                attention_factor,
                beta_fast: opt("beta_fast").unwrap_or(32.0),
                beta_slow: opt("beta_slow").unwrap_or(1.0),
                original_max_position_embeddings: original,
                truncate: r.get("truncate").and_then(Value::as_bool).unwrap_or(true),
                mscale_all_dim,
            })
        }
        other => Err(Error::Unsupported(format!(
            "rope scaling type `{other}`: Aeroxide supports default, linear, dynamic, llama3 and yarn"
        ))),
    }
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read(path).at(path)?;
        let v: Value = serde_json::from_slice(&text)?;
        let dir = path.parent();
        let modeling = |name: &str| dir.and_then(|d| std::fs::read_to_string(d.join(name)).ok());
        Self::from_value_with(&v, &modeling)
    }

    pub fn from_value(v: &Value) -> Result<Self> {
        Self::from_value_with(v, &|_| None)
    }

    /// `modeling` reads a file of the checkpoint (a remote-code `modeling_*.py`, read as text to
    /// tell variants apart; it is never run).
    pub fn from_value_with(
        raw_v: &Value,
        modeling: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let family = Family::of(raw_v, modeling)?;
        let translated = family.translate(raw_v)?;
        let v = &translated;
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
        let mut model_type = get(v, text, "model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        // Kimi K2 is the DeepSeek-V3 architecture under its own model_type.
        if model_type == "kimi_k2" {
            model_type = "deepseek_v3".into();
        }
        if model_type == "kimi_k3" || model_type == "kimi_linear" {
            return Err(Error::Unsupported(
                "Kimi K3 (`kimi_k3`): its Kimi-Linear layers (delta-rule linear attention, gated MLA, \
                 latent experts, MXFP4 weights) are not ported yet; its reference code needs CUDA and \
                 flash-attn, so a port could not be checked here"
                    .into(),
            ));
        }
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
        let rope_scaling = rope_scaling(rope_params, float("max_position_embeddings"))?;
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
            "mixtral" => {
                let w = get(v, text, "sliding_window")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize);
                vec![w; num_hidden_layers]
            }
            "qwen2" | "qwen3" | "qwen2_moe" | "qwen3_moe" => {
                let window = if flag("use_sliding_window", false) {
                    match raw(v, text, "sliding_window") {
                        None => Some(4096),
                        Some(x) => x.as_u64().map(|n| n as usize).filter(|n| *n > 0),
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

        let default_head_dim = if mt == "qwen3" || mt == "glm" {
            128
        } else {
            hidden_size / num_attention_heads
        };

        // DeepSeek's multi-head latent attention; its rotary part is `qk_rope_head_dim` wide.
        let deepseek = mt.starts_with("deepseek");
        let mla = if deepseek {
            Some(Mla {
                q_lora_rank: num("q_lora_rank"),
                kv_lora_rank: num("kv_lora_rank").unwrap_or(512),
                qk_nope_head_dim: num("qk_nope_head_dim").unwrap_or(128),
                qk_rope_head_dim: num("qk_rope_head_dim").unwrap_or(64),
                v_head_dim: num("v_head_dim").unwrap_or(128),
            })
        } else {
            None
        };
        let head_dim = match &mla {
            Some(m) => m.qk_rope_head_dim,
            None => num("head_dim").unwrap_or(default_head_dim),
        };
        let partial = float("partial_rotary_factor")
            .or_else(|| {
                rope_params
                    .and_then(|r| r.get("partial_rotary_factor"))
                    .and_then(Value::as_f64)
            })
            .unwrap_or(if mt == "glm" { 0.5 } else { 1.0 });
        let rotary_dim = (head_dim as f64 * partial) as usize;
        let rope_style = match mt {
            "glm" => RopeStyle::Complex,
            "deepseek_v2" => RopeStyle::Complex,
            "deepseek_v3" if flag("rope_interleave", true) => RopeStyle::Interleave,
            _ => RopeStyle::Half,
        };
        let (rope_attention_scaling, mscale_all_dim, yarn_factor) = match rope_scaling {
            RopeScaling::Yarn {
                attention_factor,
                mscale_all_dim,
                factor,
                ..
            } => (attention_factor as f32, mscale_all_dim, factor),
            _ => (1.0, 0.0, 1.0),
        };
        let softmax_scale = match &mla {
            Some(m) => {
                let base = ((m.qk_nope_head_dim + m.qk_rope_head_dim) as f64).powf(-0.5);
                if mscale_all_dim != 0.0 {
                    let ms = yarn_get_mscale(yarn_factor, mscale_all_dim);
                    base * ms * ms
                } else {
                    base
                }
            }
            None => (head_dim as f64).powf(-0.5),
        };

        let top_k = num("num_experts_per_tok").unwrap_or(match mt {
            "mixtral" => 2,
            "qwen2_moe" => 4,
            _ => 8,
        });
        let scaling =
            float("routed_scaling_factor").unwrap_or(if mt == "deepseek_v3" { 2.5 } else { 1.0 })
                as f32;
        // transformers aliases these three names to each other in the MoE configs.
        let experts = num("n_routed_experts")
            .or_else(|| num("num_local_experts"))
            .or_else(|| num("num_experts"));
        let moe = match mt {
            "mixtral" => Some(Moe {
                num_experts: experts.unwrap_or(8),
                top_k,
                router: Router::Softmax {
                    norm_topk_prob: true,
                },
                shared: Shared::None,
                block: "block_sparse_moe",
                proj: ["w1", "w3", "w2"],
                layers: vec![true; num_hidden_layers],
            }),
            "qwen2_moe" | "qwen3_moe" => {
                let n = experts.unwrap_or(if mt == "qwen2_moe" { 60 } else { 128 });
                let step = num("decoder_sparse_step").unwrap_or(1).max(1);
                let only: Vec<usize> = get(v, text, "mlp_only_layers")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|n| n as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                Some(Moe {
                    num_experts: n,
                    top_k,
                    router: Router::Softmax {
                        norm_topk_prob: flag("norm_topk_prob", false),
                    },
                    shared: if mt == "qwen2_moe" {
                        Shared::Gated
                    } else {
                        Shared::None
                    },
                    block: "mlp",
                    proj: ["gate_proj", "up_proj", "down_proj"],
                    layers: (0..num_hidden_layers)
                        .map(|i| !only.contains(&i) && n > 0 && (i + 1) % step == 0)
                        .collect(),
                })
            }
            "deepseek_v2" | "deepseek_v3" => {
                let v3 = mt == "deepseek_v3";
                let first_dense = num("first_k_dense_replace").unwrap_or(if v3 { 3 } else { 0 });
                let n_group = num("n_group").unwrap_or(if v3 { 8 } else { 1 });
                let topk_group = num("topk_group").unwrap_or(if v3 { 4 } else { 1 });
                let router = if v3 {
                    Router::DeepseekV3 {
                        n_group,
                        topk_group,
                        norm_topk_prob: flag("norm_topk_prob", true),
                        scaling,
                    }
                } else {
                    let method = get(v, text, "topk_method")
                        .and_then(Value::as_str)
                        .unwrap_or("greedy");
                    let group_limited = match method {
                        "greedy" => false,
                        "group_limited_greedy" => true,
                        other => return Err(Error::Unsupported(format!("topk_method `{other}`"))),
                    };
                    Router::DeepseekV2 {
                        group_limited,
                        n_group,
                        topk_group,
                        scaling,
                    }
                };
                Some(Moe {
                    num_experts: experts.unwrap_or(if v3 { 256 } else { 64 }),
                    top_k,
                    router,
                    shared: if num("n_shared_experts").unwrap_or(1) > 0 {
                        Shared::Plain
                    } else {
                        Shared::None
                    },
                    block: "mlp",
                    proj: ["gate_proj", "up_proj", "down_proj"],
                    layers: (0..num_hidden_layers).map(|i| i >= first_dense).collect(),
                })
            }
            _ => None,
        };
        let fp8_block = match get(v, text, "quantization_config") {
            None => None,
            Some(q) => match q.get("quant_method").and_then(Value::as_str) {
                Some("fp8") => {
                    if q.get("fmt")
                        .and_then(Value::as_str)
                        .is_some_and(|f| f != "e4m3")
                    {
                        return Err(Error::Unsupported(format!("fp8 format {:?}", q.get("fmt"))));
                    }
                    let b: Vec<usize> = q
                        .get("weight_block_size")
                        .and_then(Value::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_u64().map(|n| n as usize))
                                .collect()
                        })
                        .unwrap_or_default();
                    match b.as_slice() {
                        [r, c] if *r > 0 && *c > 0 => Some([*r, *c]),
                        _ => {
                            return Err(Error::Unsupported(
                                "fp8 without a 2-D weight_block_size".into(),
                            ));
                        }
                    }
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "quantization method {:?}: Aeroxide reads fine-grained FP8 checkpoints",
                        other.unwrap_or("unknown")
                    )));
                }
            },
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
            head_dim,
            rms_norm_eps: float("rms_norm_eps").unwrap_or(1e-6),
            rope_theta,
            rope_scaling,
            hidden_act,
            tie_word_embeddings: flag("tie_word_embeddings", false),
            layer_windows,
            attention_bias: matches!(
                mt,
                "llama" | "qwen3" | "qwen3_moe" | "deepseek_v2" | "deepseek_v3"
            ) && flag("attention_bias", false),
            qkv_bias: mt == "qwen2"
                || (mt == "qwen2_moe" && flag("qkv_bias", true))
                || (mt == "glm" && flag("attention_bias", true)),
            mlp_bias: matches!(mt, "llama" | "deepseek_v2") && flag("mlp_bias", false),
            module_names: family.module_names(num_hidden_layers),
            layout: family.layout(),
            rotary_dim,
            alibi: family.alibi(),
            norm_head: family.norm_head(),
            qk_norm: matches!(mt, "qwen3" | "qwen3_moe"),
            mla,
            moe,
            rope_style,
            rope_attention_scaling,
            softmax_scale,
            torch_dtype: dtype,
            fp8_block,
            model_type,
        })
    }

    /// Rotary inverse frequencies, as transformers computes them in float32.
    pub fn inv_freq(&self) -> Vec<f32> {
        self.inv_freq_for(0)
    }

    /// Rotary inverse frequencies for a sequence of `seq_len` positions (dynamic NTK depends on it).
    pub fn inv_freq_for(&self, seq_len: usize) -> Vec<f32> {
        let dim = self.rotary_dim;
        if let RopeScaling::Dynamic {
            factor,
            max_position_embeddings: max,
        } = self.rope_scaling
            && seq_len as f64 > max
        {
            let d = dim as f64;
            let base = self.rope_theta
                * ((factor * seq_len as f64 / max) - (factor - 1.0)).powf(d / (d - 2.0));
            return (0..dim)
                .step_by(2)
                .map(|i| 1.0 / (base as f32).powf(i as f32 / dim as f32))
                .collect();
        }
        let mut inv: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / (self.rope_theta as f32).powf(i as f32 / dim as f32))
            .collect();
        match self.rope_scaling {
            RopeScaling::Default | RopeScaling::Dynamic { .. } => {}
            RopeScaling::Yarn {
                factor,
                beta_fast,
                beta_slow,
                original_max_position_embeddings: old,
                truncate,
                ..
            } => {
                let base = self.rope_theta;
                let d = dim as f64;
                let corr = |rot: f64| {
                    (d * (old / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
                };
                let (mut low, mut high) = (corr(beta_fast), corr(beta_slow));
                if truncate {
                    low = low.floor();
                    high = high.ceil();
                }
                let (low, high) = (low.max(0.0) as f32, high.min(d - 1.0) as f32);
                let high = if low == high { high + 0.001 } else { high };
                let factor = factor as f32;
                for (i, f) in inv.iter_mut().enumerate() {
                    // inv was computed as 1 / pos_freq: extrapolation; interpolation divides by factor.
                    let extrapolation = *f;
                    let interpolation = 1.0 / (factor * (1.0 / extrapolation));
                    let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                    let extra_factor = 1.0 - ramp;
                    *f = interpolation * (1.0 - extra_factor) + extrapolation * extra_factor;
                }
            }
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
        v["rope_scaling"] = json!({"rope_type":"longrope","factor":4.0});
        assert!(
            Config::from_value(&v)
                .unwrap_err()
                .to_string()
                .contains("longrope")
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

/// Families whose checkpoints use their own names or layouts for an architecture transformers
/// has built in. `translate` rewrites their config into that architecture's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// Llama names: everything transformers ships with `model.layers.N.self_attn.q_proj`.
    Standard,
    /// GLM-4-9B in transformers' layout (`glm`): fused `gate_up_proj`.
    Glm,
    /// GLM-4-0414 (`glm4`): GLM plus norms after attention and after the MLP.
    Glm4,
    /// ChatGLM 2/3 and the original GLM-4-9B (`chatglm`): GLM under `transformer.encoder`.
    ChatGlm,
    /// InternLM 2 / 2.5 (`internlm2`): Llama with a grouped `wqkv`.
    InternLm2,
    /// Baichuan 1 / 2 (`baichuan`): Llama with a fused `W_pack`.
    Baichuan { alibi: bool, norm_head: bool },
}

fn set(out: &mut Value, key: &str, value: Value) {
    if let Some(o) = out.as_object_mut() {
        o.insert(key.to_string(), value);
    }
}

impl Family {
    fn of(v: &Value, modeling: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        Ok(
            match v
                .get("model_type")
                .and_then(Value::as_str)
                .unwrap_or_default()
            {
                "glm" => Self::Glm,
                "glm4" => Self::Glm4,
                "chatglm" => Self::ChatGlm,
                "internlm2" => Self::InternLm2,
                "baichuan" => {
                    // The 7B and 13B models share a model_type and differ in their modeling code: read
                    // it as text when the checkpoint ships it, else go by the config.
                    let code = modeling("modeling_baichuan.py");
                    let alibi = match &code {
                        Some(c) => c.contains("_gen_alibi_mask"),
                        None => v.get("max_position_embeddings").is_none(),
                    };
                    let norm_head = match &code {
                        Some(c) => c.contains("class NormHead"),
                        None => v.get("vocab_size").and_then(Value::as_u64) == Some(125_696),
                    };
                    Self::Baichuan { alibi, norm_head }
                }
                _ => Self::Standard,
            },
        )
    }

    fn translate(self, v: &Value) -> Result<Value> {
        let mut out = v.clone();
        let get = |k: &str| v.get(k).filter(|x| !x.is_null()).cloned();
        let flag = |k: &str, d: bool| v.get(k).and_then(Value::as_bool).unwrap_or(d);
        match v
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "glm4" => set(&mut out, "model_type", "glm".into()),
            "chatglm" => {
                for (k, why) in [
                    ("rmsnorm", true),
                    ("post_layer_norm", true),
                    ("apply_residual_connection_post_layernorm", false),
                    ("add_bias_linear", false),
                ] {
                    if flag(k, why) != why {
                        return Err(Error::Unsupported(format!("ChatGLM with `{k}: {}`", !why)));
                    }
                }
                set(&mut out, "model_type", "glm".into());
                let layers = get("num_layers").or_else(|| get("num_hidden_layers"));
                set(&mut out, "num_hidden_layers", layers.unwrap_or(Value::Null));
                set(
                    &mut out,
                    "vocab_size",
                    get("padded_vocab_size").unwrap_or(Value::Null),
                );
                set(
                    &mut out,
                    "intermediate_size",
                    get("ffn_hidden_size").unwrap_or(Value::Null),
                );
                set(
                    &mut out,
                    "head_dim",
                    get("kv_channels").unwrap_or(Value::Null),
                );
                let kv = if flag("multi_query_attention", false) {
                    get("multi_query_group_num")
                } else {
                    get("num_attention_heads")
                };
                set(&mut out, "num_key_value_heads", kv.unwrap_or(Value::Null));
                set(
                    &mut out,
                    "rms_norm_eps",
                    get("layernorm_epsilon").unwrap_or(1e-5.into()),
                );
                let ratio = v.get("rope_ratio").and_then(Value::as_f64).unwrap_or(1.0);
                set(&mut out, "rope_theta", (10000.0 * ratio).into());
                set(&mut out, "partial_rotary_factor", 0.5.into());
                set(
                    &mut out,
                    "attention_bias",
                    flag("add_qkv_bias", false).into(),
                );
                set(&mut out, "tie_word_embeddings", false.into());
                set(&mut out, "rope_scaling", Value::Null);
            }
            "internlm" => {
                set(&mut out, "model_type", "llama".into());
                let bias = flag("bias", true);
                set(&mut out, "attention_bias", bias.into());
                set(&mut out, "mlp_bias", false.into());
                let rotary = v
                    .get("rotary")
                    .cloned()
                    .unwrap_or(serde_json::json!({"base": 10000, "type": "dynamic"}));
                set(
                    &mut out,
                    "rope_theta",
                    rotary.get("base").cloned().unwrap_or(10000.into()),
                );
                let scaling = match rotary.get("type").and_then(Value::as_str) {
                    Some("dynamic") => serde_json::json!({
                        "rope_type": "dynamic",
                        "factor": rotary.get("scaling_factor").and_then(Value::as_f64).unwrap_or(1.0),
                        "original_max_position_embeddings": get("max_position_embeddings").unwrap_or(2048.into()),
                    }),
                    Some("origin") | None => Value::Null,
                    Some(other) => {
                        return Err(Error::Unsupported(format!(
                            "InternLM rotary type `{other}`"
                        )));
                    }
                };
                set(&mut out, "rope_scaling", scaling);
            }
            "internlm2" => {
                set(&mut out, "model_type", "llama".into());
                set(&mut out, "attention_bias", flag("bias", false).into());
                set(&mut out, "mlp_bias", false.into());
            }
            "internlm3" => {
                let qkv = flag("qkv_bias", flag("attention_bias", false));
                let mlp = flag("bias", flag("mlp_bias", false));
                if qkv != mlp {
                    return Err(Error::Unsupported(
                        "InternLM3 with qkv_bias different from bias".into(),
                    ));
                }
                set(&mut out, "model_type", "llama".into());
                set(&mut out, "attention_bias", qkv.into());
                set(&mut out, "mlp_bias", mlp.into());
            }
            "baichuan" => {
                set(&mut out, "model_type", "llama".into());
                set(&mut out, "attention_bias", false.into());
                set(&mut out, "mlp_bias", false.into());
            }
            _ => {}
        }
        Ok(out)
    }

    fn module_names(self, layers: usize) -> crate::plan::LayerNames {
        let mut n = crate::plan::LayerNames {
            max_layers: Some(layers),
            ..crate::plan::LayerNames::default()
        };
        match self {
            Self::ChatGlm => {
                n.embed = "transformer.embedding.word_embeddings".into();
                n.layer_prefix = "transformer.encoder.layers".into();
                n.norm = "transformer.encoder.final_layernorm".into();
                n.lm_head = "transformer.output_layer".into();
            }
            Self::InternLm2 => {
                n.embed = "model.tok_embeddings".into();
                n.lm_head = "output".into();
            }
            _ => {}
        }
        n
    }

    fn layout(self) -> Layout {
        let mut l = Layout::llama();
        match self {
            Self::Standard => {}
            Self::Glm | Self::Glm4 => {
                l.mlp = MlpNames::FusedGateUp {
                    gate_up: "mlp.gate_up_proj".into(),
                    down: "mlp.down_proj".into(),
                };
                if self == Self::Glm4 {
                    l.sandwich = Some((
                        "post_self_attn_layernorm".into(),
                        "post_mlp_layernorm".into(),
                    ));
                }
            }
            Self::ChatGlm => {
                l.qkv = Qkv::Fused("self_attention.query_key_value".into());
                l.o = "self_attention.dense".into();
                l.mlp = MlpNames::FusedGateUp {
                    gate_up: "mlp.dense_h_to_4h".into(),
                    down: "mlp.dense_4h_to_h".into(),
                };
            }
            Self::InternLm2 => {
                l.input_norm = "attention_norm".into();
                l.post_attention_norm = "ffn_norm".into();
                l.qkv = Qkv::Grouped("attention.wqkv".into());
                l.o = "attention.wo".into();
                l.mlp = MlpNames::Separate {
                    gate: "feed_forward.w1".into(),
                    up: "feed_forward.w3".into(),
                    down: "feed_forward.w2".into(),
                };
            }
            Self::Baichuan { .. } => l.qkv = Qkv::Fused("self_attn.W_pack".into()),
        }
        l
    }

    fn alibi(self) -> bool {
        matches!(self, Self::Baichuan { alibi: true, .. })
    }

    fn norm_head(self) -> bool {
        matches!(
            self,
            Self::Baichuan {
                norm_head: true,
                ..
            }
        )
    }
}
