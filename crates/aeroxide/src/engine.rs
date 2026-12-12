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
use safetensors::SafeTensors;

use crate::config::Config;
use crate::error::{Error, IoContext, Result};
use crate::kernels::RawDtype;
use crate::model::{self, KvCache, QuantMeta, RawTensor, Rope, Weights};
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
    /// Split into AirLLM's 4-bit or 8-bit compressed layers (`splitted_model.4bit` / `.8bit`).
    pub compression: Option<crate::quant::Compression>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            layer_shards_saving_path: None,
            prefetching: true,
            dtype: None,
            device: Device::Cpu,
            resident_bytes: 0,
            compression: None,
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
    /// LoRA adapters per decoder layer, applied in every forward pass.
    adapter: Option<Vec<HashMap<String, model::Lora>>>,
    /// Row norms of the head, computed once (`NormHead`).
    head_norms: Option<Tensor>,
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

/// Map one module's file. Weight matrices stay in the map when they can be read there
/// (CPU, float32 compute); the rest is decoded to `dtype` on `device`. `populate` reads the whole
/// file in now, on the calling thread, which is what makes prefetching overlap the disk.
pub fn load_module(
    split_path: &Path,
    module: &str,
    dtype: DType,
    device: &Device,
    populate: bool,
    fp8_block: Option<[usize; 2]>,
) -> Result<Weights> {
    let path = layer_file(split_path, module);
    let file = std::fs::File::open(&path).at(&path)?;
    // SAFETY: split files are written once by `split` and only read afterwards.
    let map = unsafe { memmap2::Mmap::map(&file) }.at(&path)?;
    let bad = |e: safetensors::SafeTensorError| Error::Checkpoint {
        path: path.clone(),
        message: e.to_string(),
    };
    let (header_len, meta) = SafeTensors::read_metadata(&map).map_err(bad)?;
    let data_start = 8 + header_len;
    if populate {
        // Start reading the file from disk now, without mapping its pages: a cold layer arrives
        // while the previous one computes, and a cached one costs nothing extra. Routed experts
        // are left out: a token reads only the few it is routed to.
        let infos = meta.tensors();
        if infos.keys().any(|n| n.contains(".experts.")) {
            for (name, info) in &infos {
                if !name.contains(".experts.") {
                    let (s, e) = info.data_offsets;
                    let _ = map.advise_range(memmap2::Advice::WillNeed, data_start + s, e - s);
                }
            }
        } else {
            let _ = map.advise(memmap2::Advice::WillNeed);
        }
    }
    let map = std::sync::Arc::new(map);
    let keep_raw = device.is_cpu() && dtype == DType::F32;
    let mut tensors = HashMap::new();
    let mut raw = HashMap::new();
    let infos = meta.tensors();
    let bytes_of = |n: &str| -> Option<&[u8]> {
        let i = infos.get(n)?;
        Some(&map[data_start + i.data_offsets.0..data_start + i.data_offsets.1])
    };
    let f32s = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    for (name, info) in &infos {
        let name = name.clone();
        let short = name.strip_prefix(module).unwrap_or(&name).to_string();
        let (s, e) = (
            data_start + info.data_offsets.0,
            data_start + info.data_offsets.1,
        );
        // AirLLM compression: the codes, read in place; the absmax stays raw beside them; the
        // code table and quant state are read once here.
        if short.contains(".4bit.") || short.contains(".8bit.") {
            if short.ends_with(".absmax") {
                raw.insert(
                    short,
                    RawTensor {
                        dtype: RawDtype::F32,
                        shape: info.shape.clone(),
                        start: s,
                        end: e,
                        quant: None,
                    },
                );
            }
            continue;
        }
        let q4 = format!("{name}.4bit.quant_state.bitsandbytes__nf4");
        let q8 = format!("{name}.8bit.code");
        let quant = if let Some(state) = bytes_of(&q4) {
            let st: serde_json::Value = serde_json::from_slice(state)?;
            let shape: Vec<usize> = st["shape"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let round = st["dtype"]
                .as_str()
                .and_then(crate::quant::Round::from_name);
            let code = bytes_of(&format!("{name}.4bit.quant_map")).map(f32s);
            match (
                shape.len(),
                round,
                code,
                st["blocksize"].as_u64(),
                st["quant_type"].as_str(),
            ) {
                (2, Some(round), Some(code), Some(bs), Some("nf4")) => Some((
                    shape,
                    QuantMeta {
                        tag: "4bit",
                        code,
                        nibbles: true,
                        blocksize: bs as usize,
                        round,
                    },
                )),
                _ => {
                    return Err(Error::Checkpoint {
                        path: path.clone(),
                        message: format!("bad 4-bit quant state of {name}: {st}"),
                    });
                }
            }
        } else {
            bytes_of(&q8).map(|code| {
                (
                    info.shape.clone(),
                    QuantMeta {
                        tag: "8bit",
                        code: f32s(code),
                        nibbles: false,
                        blocksize: crate::quant::Compression::Bits8.blocksize(),
                        round: crate::quant::Round::F16,
                    },
                )
            })
        };
        if let Some((shape, q)) = quant {
            if !keep_raw {
                return Err(Error::Unsupported("compressed layers on a GPU".into()));
            }
            raw.insert(
                short,
                RawTensor {
                    dtype: RawDtype::F32,
                    shape,
                    start: s,
                    end: e,
                    quant: Some(q),
                },
            );
            continue;
        }
        let (s, e) = (
            data_start + info.data_offsets.0,
            data_start + info.data_offsets.1,
        );
        let raw_dtype = match info.dtype {
            safetensors::Dtype::BF16 => Some(RawDtype::BF16),
            safetensors::Dtype::F16 => Some(RawDtype::F16),
            safetensors::Dtype::F32 => Some(RawDtype::F32),
            safetensors::Dtype::F8_E4M3 => Some(RawDtype::F8E4M3),
            _ => None,
        };
        if let (true, 2, Some(rd)) = (keep_raw, info.shape.len(), raw_dtype) {
            raw.insert(
                short,
                RawTensor {
                    dtype: rd,
                    shape: info.shape.clone(),
                    start: s,
                    end: e,
                    quant: None,
                },
            );
            continue;
        }
        let src = st_dtype(info.dtype)?;
        let t = Tensor::from_raw_buffer(&map[s..e], src, &info.shape, &Device::Cpu)?;
        let t = if src == dtype { t } else { t.to_dtype(dtype)? };
        let t = if device.is_cpu() {
            t
        } else {
            t.to_device(device)?
        };
        tensors.insert(short, t);
    }
    Ok(Weights {
        module: module.to_string(),
        tensors,
        map: (!raw.is_empty()).then_some(map),
        raw,
        fp8_block,
        lora: HashMap::new(),
        train: false,
    })
}

impl Aeroxide {
    /// Split the checkpoint if needed, then get ready to stream it.
    pub fn from_pretrained(model: &str, opts: Options) -> Result<Self> {
        let model_path = split::resolve_checkpoint(model)?;
        let config = Config::from_file(&model_path.join("config.json"))?;
        let names = config.module_names.clone();
        if opts.compression.is_some() && config.fp8_block.is_some() {
            return Err(Error::Unsupported(
                "compressing an FP8 checkpoint again".into(),
            ));
        }
        let report = split::split_and_save_layers(
            &model_path,
            opts.layer_shards_saving_path.as_deref(),
            &names,
            opts.compression,
        )?;
        let head_file = if config.tie_word_embeddings {
            format!("{}.", names.embed)
        } else if report
            .layers
            .iter()
            .any(|l| *l == format!("{}.", names.lm_head))
        {
            format!("{}.", names.lm_head)
        } else {
            return Err(Error::Checkpoint {
                path: model_path.clone(),
                message: "the config does not tie the embeddings, and there is no lm_head".into(),
            });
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
        let generation_config = GenerationConfig::from_dir(&model_path)?;
        Ok(Self {
            rope: Rope::new(&config),
            caches: (0..config.num_hidden_layers)
                .map(|_| KvCache::default())
                .collect(),
            split_path: report.saving_path,
            model_path,
            tokenizer,
            generation_config,
            profile: Profile::default(),
            names,
            dtype,
            opts,
            resident: HashMap::new(),
            resident_used: 0,
            head_file,
            adapter: None,
            head_norms: None,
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

    /// Load one module of the split by its file name (`model.norm.`), for training and tools.
    pub fn load_named(&self, module: &str) -> Result<Weights> {
        load_module(
            &self.split_path,
            module,
            self.dtype,
            &self.opts.device,
            false,
            self.config.fp8_block,
        )
    }

    /// Load decoder layer `i`, with the adapter attached when one is loaded.
    pub fn load_layer(&self, i: usize) -> Result<Weights> {
        let mut w = self.load_named(&self.module_file(&Module::Layer(i)))?;
        if let Some(a) = &self.adapter {
            w.lora = a.get(i).cloned().unwrap_or_default();
        }
        Ok(w)
    }

    /// Load the output head (the embedding table when they are tied).
    pub fn load_head(&self) -> Result<Weights> {
        self.load_named(&self.head_file)
    }

    /// cos/sin tables for positions `start..start + len`.
    pub fn rope_tables(&self, start: usize, len: usize) -> Result<(Tensor, Tensor)> {
        self.rope.tables(start, len, self.dtype, &self.opts.device)
    }

    /// Use a LoRA adapter saved by `Trainer::save_adapter` (AirLLM's `lora_state_dict` names) in
    /// every forward pass.
    pub fn load_adapter(&mut self, path: &Path, alpha: f64) -> Result<()> {
        let t = candle_core::safetensors::load(path, &Device::Cpu)?;
        let prefix = format!("{}.", self.config.module_names.layer_prefix);
        let mut layers: Vec<HashMap<String, model::Lora>> =
            vec![HashMap::new(); self.config.num_hidden_layers];
        for (k, a) in &t {
            let Some(rest) = k
                .strip_prefix(&prefix)
                .and_then(|r| r.strip_suffix(".lora_A"))
            else {
                continue;
            };
            let (idx, base) = rest
                .split_once('.')
                .ok_or_else(|| Error::Value(format!("bad adapter key {k}")))?;
            let i: usize = idx
                .parse()
                .map_err(|_| Error::Value(format!("bad adapter key {k}")))?;
            let b = t
                .get(&format!("{prefix}{i}.{base}.lora_B"))
                .ok_or_else(|| Error::Value(format!("{k} has no lora_B")))?;
            let r = a.dim(0)?;
            let slot = layers
                .get_mut(i)
                .ok_or_else(|| Error::Value(format!("{k}: no layer {i}")))?;
            slot.insert(
                base.to_string(),
                model::Lora {
                    a: a.to_dtype(DType::F32)?,
                    b: b.to_dtype(DType::F32)?,
                    scaling: alpha / r as f64,
                },
            );
        }
        if layers.iter().all(HashMap::is_empty) {
            return Err(Error::Value(format!(
                "no LoRA tensors in {}",
                path.display()
            )));
        }
        self.adapter = Some(layers);
        Ok(())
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
        self.forward_inner(ids, false)
    }

    /// Like `forward`, but computes the logits of the last position only: `(1, vocab)`.
    pub fn forward_last(&mut self, ids: &[u32]) -> Result<Tensor> {
        self.forward_inner(ids, true)
    }

    fn forward_inner(&mut self, ids: &[u32], last_only: bool) -> Result<Tensor> {
        if ids.is_empty() {
            return Err(Error::Value("forward needs at least one token".into()));
        }
        let start = self.cached_len();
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
        let (cos, sin) = self
            .rope
            .tables(start, ids.len(), self.dtype, &self.opts.device)?;

        let split_path = self.split_path.clone();
        let (dtype, device) = (self.dtype, self.opts.device.clone());
        let prefetch = self.opts.prefetching;
        let fp8_block = self.config.fp8_block;
        let embed_file = self.module_file(&Module::Embed);
        let embed_is_head = self.head_file == embed_file;
        let result = std::thread::scope(|scope| -> Result<Tensor> {
            let (tx, rx) = mpsc::sync_channel::<Result<(Weights, Duration)>>(0);
            if prefetch {
                let to_load = to_load.clone();
                let split_path = split_path.clone();
                let device = device.clone();
                scope.spawn(move || {
                    for f in &to_load {
                        let t = Instant::now();
                        let populate = *f != embed_file || embed_is_head;
                        let w = load_module(&split_path, f, dtype, &device, populate, fp8_block)
                            .map(|w| (w, t.elapsed()));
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
                    let w = load_module(&split_path, f, dtype, &device, false, fp8_block)?;
                    let d = t.elapsed();
                    self.profile.load += d;
                    self.profile.wait += d;
                    std::sync::Arc::new(w)
                };
                self.profile.peak_module_bytes = self.profile.peak_module_bytes.max(w.bytes());

                let t = Instant::now();
                let next = match m {
                    Module::Embed => model::embed(&w, ids, self.dtype, &self.opts.device)?,
                    Module::Layer(i) => {
                        let h = x
                            .as_ref()
                            .ok_or_else(|| Error::Value("no hidden state".into()))?;
                        let with_adapter;
                        let wl: &Weights = match self.adapter.as_ref().and_then(|a| a.get(*i)) {
                            Some(l) if !l.is_empty() => {
                                let mut c = (*w).clone();
                                c.lora = l.clone();
                                with_adapter = c;
                                &with_adapter
                            }
                            _ => &w,
                        };
                        model::decoder_layer(
                            wl,
                            &self.config,
                            *i,
                            h,
                            &cos,
                            &sin,
                            &mut self.caches[*i],
                        )?
                    }
                    Module::Norm => {
                        let h = x
                            .as_ref()
                            .ok_or_else(|| Error::Value("no hidden state".into()))?;
                        model::rms_norm(h, w.get("weight")?, self.config.rms_norm_eps)?
                    }
                    Module::Head => {
                        let h = x
                            .as_ref()
                            .ok_or_else(|| Error::Value("no hidden state".into()))?;
                        let t = h.dim(1)?;
                        let logits = if last_only && t > 1 {
                            model::lm_head(&w, &h.narrow(1, t - 1, 1)?)?
                        } else {
                            model::lm_head(&w, h)?
                        };
                        if self.config.norm_head {
                            if self.head_norms.is_none() {
                                let n = model::head_row_norms(&w)?;
                                let len = n.len();
                                self.head_norms = Some(Tensor::from_vec(n, len, logits.device())?);
                            }
                            let norms = self
                                .head_norms
                                .as_ref()
                                .ok_or_else(|| Error::Value("no head norms".into()))?;
                            logits.broadcast_div(&norms.to_dtype(logits.dtype())?)?
                        } else {
                            logits
                        }
                    }
                };
                self.profile.compute += t.elapsed();
                x = Some(next);

                if !self.resident.contains_key(f)
                    && self.resident_used + w.bytes() <= self.opts.resident_bytes
                {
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
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            let dir = self.model_path.display();
            Error::Tokenizer(format!(
                "no tokenizer.json in {dir}. Pass the prompt as ids with --prompt-ids, or write a \
                 tokenizer.json once with transformers: `python -c \"from transformers import \
                 AutoTokenizer as T; T.from_pretrained('{dir}').save_pretrained('{dir}')\"` \
                 (checkpoints whose tokenizer is remote code need trust_remote_code=True, which runs \
                 that code)"
            ))
        })?;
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
        tok.decode(ids, true)
            .map_err(|e| Error::Tokenizer(e.to_string()))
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
        if let Some(v) = opts.max_new_tokens {
            g.max_new_tokens = Some(v);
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
        let cfg = self.generation_config(opts);
        let limit = cfg.new_tokens(prompt.len());
        let eos = cfg.eos_token_ids.clone();
        let mut sampler = Sampler::new(cfg, prompt.len(), opts.seed)?;
        let mut context = prompt.to_vec();
        let mut out = Vec::new();
        let mut logits = self.forward_last(prompt)?;
        loop {
            let mut last = logits.get(logits.dim(0)? - 1)?.to_vec1::<f32>()?;
            let next = sampler.sample(&mut last, &context);
            out.push(next);
            context.push(next);
            on_token(next);
            if eos.contains(&next) || out.len() >= limit {
                break;
            }
            logits = self.forward_last(&[next])?;
        }
        Ok(out)
    }
}

/// How to pick tokens. `None` takes the value from the model's `generation_config.json`.
#[derive(Clone, Debug, Default)]
pub struct GenerateOptions {
    pub max_new_tokens: Option<usize>,
    pub do_sample: Option<bool>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: u64,
}
