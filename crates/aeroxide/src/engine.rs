//! Layer-streaming inference: the port of `AirLLMBaseModel`.
//!
//! AirLLM splits the checkpoint into one file per module, then runs each forward pass by loading a
//! module's weights, running it and dropping them before the next one, with the next module's
//! load overlapped on a worker thread. Peak memory is about two modules plus the key/value cache,
//! not the whole model. This does the same with memory-mapped safetensors and a loader thread.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use candle_core::{DType, Device, Tensor};
use memmap2::Mmap;
use safetensors::SafeTensors;

use crate::config::Config;
use crate::error::{Error, IoContext, Result};
use crate::model::{self, KvCache, Rope, Weights};
use crate::plan::LayerNames;
use crate::sample::{GenerationConfig, Sampler};
use crate::split::{self, layer_file};

/// How to run a model.
#[derive(Clone, Debug)]
pub struct Options {
    /// Where the split goes; by default inside the checkpoint directory.
    pub layer_shards_saving_path: Option<PathBuf>,
    /// Overlap the next module's load with the current module's compute.
    pub prefetching: bool,
    /// Compute dtype. `None` picks float32 on the CPU and the checkpoint's dtype on a GPU.
    pub dtype: Option<DType>,
    pub device: Device,
    /// Keep up to this many bytes of decoded module weights in memory between forward passes
    /// instead of streaming them again. 0 streams everything, like AirLLM.
    pub resident_bytes: usize,
    pub max_seq_len: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            layer_shards_saving_path: None,
            prefetching: true,
            dtype: None,
            device: Device::Cpu,
            resident_bytes: 0,
            max_seq_len: 512,
        }
    }
}

/// Where the time of the forward passes went.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub load: Duration,
    pub wait: Duration,
    pub compute: Duration,
    pub passes: usize,
    pub peak_module_bytes: usize,
}

/// One streamed module.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Module {
    Embed,
    Layer(usize),
    Norm,
    Head,
}

/// A layer-streaming causal language model.
pub struct Aeroxide {
    pub config: Config,
    pub model_path: PathBuf,
    pub split_path: PathBuf,
    pub tokenizer: Option<tokenizers::Tokenizer>,
    pub eos_token_ids: Vec<u32>,
    pub generation_config: GenerationConfig,
    pub profile: Profile,
    names: LayerNames,
    opts: Options,
    dtype: DType,
    rope: Rope,
    caches: Vec<KvCache>,
    resident: HashMap<String, std::sync::Arc<Weights>>,
    resident_used: usize,
    head_file: String,
}

fn map(path: &Path) -> Result<Mmap> {
    let f = std::fs::File::open(path).at(path)?;
    // SAFETY: split files are written once by `split` and only read afterwards.
    unsafe { Mmap::map(&f) }.at(path)
}

fn st_dtype(d: safetensors::Dtype) -> Result<DType> {
    use safetensors::Dtype as S;
    Ok(match d {
        S::F32 => DType::F32,
        S::F16 => DType::F16,
        S::BF16 => DType::BF16,
        S::F64 => DType::F64,
        S::I64 => DType::I64,
        S::U32 => DType::U32,
        S::U8 => DType::U8,
        other => {
            return Err(Error::Unsupported(format!(
                "tensor dtype {other:?} (quantized checkpoints are not supported yet)"
            )));
        }
    })
}

/// Read one module's file and decode its tensors to `dtype` on `device`.
pub fn load_module(split_path: &Path, module: &str, dtype: DType, device: &Device) -> Result<Weights> {
    let path = layer_file(split_path, module);
    let bytes = map(&path)?;
    let st = SafeTensors::deserialize(&bytes).map_err(|e| Error::Checkpoint {
        path: path.clone(),
        message: e.to_string(),
    })?;
    let mut tensors = HashMap::with_capacity(st.len());
    for (name, view) in st.tensors() {
        let src = st_dtype(view.dtype())?;
        let t = Tensor::from_raw_buffer(view.data(), src, view.shape(), &Device::Cpu)?;
        let t = if src == dtype { t } else { t.to_dtype(dtype)? };
        let t = if device.is_cpu() { t } else { t.to_device(device)? };
        let short = name.strip_prefix(module).unwrap_or(&name).to_string();
        tensors.insert(short, t);
    }
    Ok(Weights {
        module: module.to_string(),
        tensors,
    })
}

impl Aeroxide {
    /// Split the checkpoint if needed, then get ready to stream it.
    pub fn from_pretrained(model: &str, opts: Options) -> Result<Self> {
        let model_path = split::resolve_checkpoint(model)?;
        let config = Config::from_file(&model_path.join("config.json"))?;
        let names = LayerNames::default();
        let report = split::split_and_save_layers(
            &model_path,
            opts.layer_shards_saving_path.as_deref(),
            &names,
        )?;
        let head_file = if report.layers.iter().any(|l| l == "lm_head.") {
            "lm_head.".to_string()
        } else {
            "model.embed_tokens.".to_string()
        };
        let tokenizer = tokenizers::Tokenizer::from_file(model_path.join("tokenizer.json")).ok();
        let dtype = opts.dtype.unwrap_or(if opts.device.is_cpu() {
            DType::F32
        } else {
            match config.torch_dtype.as_deref() {
                Some("float32") => DType::F32,
                Some("float16") => DType::F16,
                _ => DType::BF16,
            }
        });
        let eos_token_ids = read_eos(&model_path);
        let generation_config = GenerationConfig::from_dir(&model_path);
        Ok(Self {
            rope: Rope::new(&config),
            caches: (0..config.num_hidden_layers).map(|_| KvCache::default()).collect(),
            split_path: report.saving_path,
            model_path,
            tokenizer,
            eos_token_ids,
            generation_config,
            profile: Profile::default(),
            names,
            dtype,
            opts,
            resident: HashMap::new(),
            resident_used: 0,
            head_file,
            config,
        })
    }

    fn module_file(&self, m: &Module) -> String {
        match m {
            Module::Embed => format!("{}.", self.names.embed),
            Module::Layer(i) => format!("{}.{i}.", self.names.layer_prefix),
            Module::Norm => format!("{}.", self.names.norm),
            Module::Head => self.head_file.clone(),
        }
    }

    /// Forget the key/value cache.
    pub fn reset(&mut self) {
        for c in &mut self.caches {
            *c = KvCache::default();
        }
    }

    /// Positions already in the cache.
    pub fn cached_len(&self) -> usize {
        self.caches.first().map_or(0, KvCache::len)
    }

    /// Run `ids` after the cached positions; returns float32 logits `(ids.len(), vocab)`.
    pub fn forward(&mut self, ids: &[u32]) -> Result<Tensor> {
        if ids.is_empty() {
            return Err(Error::Value("forward needs at least one token".into()));
        }
        let start = self.cached_len();
        if start + ids.len() > self.opts.max_seq_len {
            return Err(Error::Value(format!(
                "sequence of {} tokens is longer than max_seq_len {}",
                start + ids.len(),
                self.opts.max_seq_len
            )));
        }
        let modules: Vec<Module> = std::iter::once(Module::Embed)
            .chain((0..self.config.num_hidden_layers).map(Module::Layer))
            .chain([Module::Norm, Module::Head])
            .collect();
        let files: Vec<String> = modules.iter().map(|m| self.module_file(m)).collect();
        let to_load: Vec<String> = files
            .iter()
            .filter(|f| !self.resident.contains_key(*f))
            .cloned()
            .collect();
        let (cos, sin) = self.rope.tables(start, ids.len(), self.dtype, &self.opts.device)?;

        let split_path = self.split_path.clone();
        let (dtype, device) = (self.dtype, self.opts.device.clone());
        let prefetch = self.opts.prefetching;
        let result = std::thread::scope(|scope| -> Result<Tensor> {
            let (tx, rx) = mpsc::sync_channel::<Result<(Weights, Duration)>>(0);
            if prefetch {
                let to_load = to_load.clone();
                let split_path = split_path.clone();
                let device = device.clone();
                scope.spawn(move || {
                    for f in &to_load {
                        let t = Instant::now();
                        let w = load_module(&split_path, f, dtype, &device).map(|w| (w, t.elapsed()));
                        let failed = w.is_err();
                        if tx.send(w).is_err() || failed {
                            break;
                        }
                    }
                });
            } else {
                drop(tx);
            }

            let mut x: Option<Tensor> = None;
            for (m, f) in modules.iter().zip(&files) {
                let w: std::sync::Arc<Weights> = if let Some(w) = self.resident.get(f) {
                    w.clone()
                } else if prefetch {
                    let t = Instant::now();
                    let (w, load) = rx
                        .recv()
                        .map_err(|_| Error::Value("the loader thread stopped".into()))??;
                    self.profile.wait += t.elapsed();
                    self.profile.load += load;
                    std::sync::Arc::new(w)
                } else {
                    let t = Instant::now();
                    let w = load_module(&split_path, f, dtype, &device)?;
                    let d = t.elapsed();
                    self.profile.load += d;
                    self.profile.wait += d;
                    std::sync::Arc::new(w)
                };
                self.profile.peak_module_bytes = self.profile.peak_module_bytes.max(w.bytes());

                let t = Instant::now();
                let next = match m {
                    Module::Embed => model::embed(&w, ids)?,
                    Module::Layer(i) => {
                        let h = x.as_ref().ok_or_else(|| Error::Value("no hidden state".into()))?;
                        model::decoder_layer(&w, &self.config, h, &cos, &sin, &mut self.caches[*i])?
                    }
                    Module::Norm => {
                        let h = x.as_ref().ok_or_else(|| Error::Value("no hidden state".into()))?;
                        model::rms_norm(h, w.get("weight")?, self.config.rms_norm_eps)?
                    }
                    Module::Head => {
                        let h = x.as_ref().ok_or_else(|| Error::Value("no hidden state".into()))?;
                        model::lm_head(&w, h)?
                    }
                };
                self.profile.compute += t.elapsed();
                x = Some(next);

                if !self.resident.contains_key(f) && self.resident_used + w.bytes() <= self.opts.resident_bytes {
                    self.resident_used += w.bytes();
                    self.resident.insert(f.clone(), w);
                }
            }
            drop(rx);
            let logits = x.ok_or_else(|| Error::Value("no output".into()))?;
            Ok(logits.squeeze(0)?.to_dtype(DType::F32)?)
        });
        self.profile.passes += 1;
        result
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Tokenizer(format!("no tokenizer.json in {}", self.model_path.display())))?;
        Ok(tok
            .encode(text, true)
            .map_err(|e| Error::Tokenizer(e.to_string()))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Tokenizer("no tokenizer".into()))?;
        tok.decode(ids, true).map_err(|e| Error::Tokenizer(e.to_string()))
    }

    /// The sampling settings `generate` uses: the model's `generation_config.json` with the
    /// overrides of `opts` applied.
    pub fn generation_config(&self, opts: &GenerateOptions) -> GenerationConfig {
        let mut g = self.generation_config.clone();
        if let Some(v) = opts.do_sample {
            g.do_sample = v;
        }
        if let Some(v) = opts.temperature {
            g.temperature = v;
        }
        if let Some(v) = opts.top_k {
            g.top_k = v;
        }
        if let Some(v) = opts.top_p {
            g.top_p = v;
        }
        if let Some(v) = opts.repetition_penalty {
            g.repetition_penalty = v;
        }
        g
    }

    /// Generate up to `opts.max_new_tokens` tokens after `prompt`, calling `on_token` with each.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        opts: &GenerateOptions,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.reset();
        let mut sampler = Sampler::new(self.generation_config(opts), opts.seed);
        let mut context = prompt.to_vec();
        let mut out = Vec::new();
        let mut logits = self.forward(prompt)?;
        while out.len() < opts.max_new_tokens {
            let mut last = logits.get(logits.dim(0)? - 1)?.to_vec1::<f32>()?;
            let next = sampler.sample(&mut last, &context);
            out.push(next);
            context.push(next);
            on_token(next);
            if self.eos_token_ids.contains(&next) || out.len() == opts.max_new_tokens {
                break;
            }
            logits = self.forward(&[next])?;
        }
        Ok(out)
    }
}

/// How to pick tokens. `None` takes the value from the model's `generation_config.json`.
#[derive(Clone, Debug)]
pub struct GenerateOptions {
    pub max_new_tokens: usize,
    pub do_sample: Option<bool>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: u64,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 20,
            do_sample: None,
            temperature: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            seed: 0,
        }
    }
}

fn read_eos(model_path: &Path) -> Vec<u32> {
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        match v.get("eos_token_id") {
            Some(serde_json::Value::Number(n)) => n.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
            Some(serde_json::Value::Array(a)) => a.iter().filter_map(|n| n.as_u64().map(|n| n as u32)).collect(),
            _ => Vec::new(),
        }
    };
    for file in ["generation_config.json", "config.json"] {
        if let Ok(text) = std::fs::read(model_path.join(file))
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&text)
        {
            let found = ids(&v);
            if !found.is_empty() {
                return found;
            }
        }
    }
    Vec::new()
}
