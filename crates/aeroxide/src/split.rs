//! Split a checkpoint into one safetensors file per module.
//!
//! Port of `split_and_save_layers`, `find_or_create_local_splitted_path`, `check_space` and
//! `link_or_copy_file` from `airllm/utils.py`. The output directory has the same layout AirLLM
//! writes (`<module>.safetensors` plus a `<module>.safetensors.done` marker), so a model split by
//! either tool loads in the other.
//!
//! AirLLM loads every source shard into RAM and re-saves each module. Here the shards are memory
//! mapped and each module's tensor bytes are copied straight into its file: no decoding, and the
//! peak memory is the page cache the kernel lends, not a copy of the shard.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use memmap2::Mmap;
use safetensors::SafeTensors;

use crate::error::{Error, IoContext, Result};
use crate::kernels::RawDtype;
use crate::plan::{LayerNames, layer_owner, passthrough, plan_layers};
use crate::quant::{self, Compression, Round};
use safetensors::{Dtype, tensor::TensorView};

pub const SPLIT_DIR: &str = "splitted_model";

/// Where the per-module files go: `splitted_model`, or `splitted_model.4bit` / `.8bit`.
pub fn saving_path(
    checkpoint: &Path,
    saving_root: Option<&Path>,
    compression: Option<Compression>,
) -> PathBuf {
    let dir = match compression {
        Some(c) => format!("{SPLIT_DIR}.{}", c.tag()),
        None => SPLIT_DIR.to_string(),
    };
    saving_root.unwrap_or(checkpoint).join(dir)
}

/// The file of one module: `model.layers.3.` -> `model.layers.3.safetensors`.
pub fn layer_file(saving_path: &Path, layer: &str) -> PathBuf {
    saving_path.join(format!("{layer}safetensors"))
}

fn done_marker(saving_path: &Path, layer: &str) -> PathBuf {
    saving_path.join(format!("{layer}safetensors.done"))
}

/// `SafetensorModelPersister.model_persist_exist`.
pub fn layer_saved(saving_path: &Path, layer: &str) -> bool {
    let mmap = saving_path.join(format!("{layer}mmap"));
    let mmap_done = saving_path.join(format!("{layer}mmap.done"));
    if mmap.exists() && mmap_done.exists() {
        return true;
    }
    layer_file(saving_path, layer).exists() && done_marker(saving_path, layer).exists()
}

fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).at(path)?;
    // SAFETY: the checkpoint is opened read-only and is not expected to change while mapped;
    // a concurrent writer could change bytes under us, which safetensors then reads as data.
    unsafe { Mmap::map(&file) }.at(path)
}

fn header_keys(path: &Path) -> Result<Vec<String>> {
    let map = map_file(path)?;
    let (_, meta) = SafeTensors::read_metadata(&map).map_err(|e| Error::Checkpoint {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let mut keys: Vec<String> = meta.tensors().into_keys().collect();
    keys.sort();
    Ok(keys)
}

/// The checkpoint's `weight_map`: tensor name -> file holding it.
pub fn read_index(checkpoint: &Path) -> Result<IndexMap<String, String>> {
    let st_index = checkpoint.join("model.safetensors.index.json");
    let st_single = checkpoint.join("model.safetensors");
    if st_index.exists() {
        let text = std::fs::read(&st_index).at(&st_index)?;
        let v: serde_json::Value = serde_json::from_slice(&text)?;
        let map = v
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| Error::Checkpoint {
                path: st_index.clone(),
                message: "no weight_map".into(),
            })?;
        return Ok(map
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect());
    }
    if st_single.exists() {
        return Ok(header_keys(&st_single)?
            .into_iter()
            .map(|k| (k, "model.safetensors".to_string()))
            .collect());
    }
    if checkpoint.join("pytorch_model.bin.index.json").exists()
        || checkpoint.join("pytorch_model.bin").exists()
    {
        return Err(Error::Unsupported(format!(
            "{} holds a PyTorch pickle checkpoint (pytorch_model.bin); Aeroxide reads safetensors only. \
             Convert it once with `python -c \"from transformers import AutoModelForCausalLM as M; \
             M.from_pretrained('{0}').save_pretrained('{0}', safe_serialization=True)\"`",
            checkpoint.display()
        )));
    }
    Err(Error::NotFound(format!(
        "No model weights found under {}. Expected one of: \
         model.safetensors(.index.json) or pytorch_model.bin(.index.json).",
        checkpoint.display()
    )))
}

fn gib(b: u64) -> String {
    format!("{:.2}", b as f64 / 1024.0 / 1024.0 / 1024.0)
}

fn dir_entries_size(dir: &Path) -> u64 {
    // glob('*') skips names starting with a dot; getsize follows symlinks.
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .filter_map(|e| std::fs::metadata(e.path()).ok())
        .map(|m| m.len())
        .sum()
}

/// `check_space`: fail before writing when the split would not fit.
pub fn check_space(
    checkpoint: &Path,
    saving_root: Option<&Path>,
    compression: Option<Compression>,
) -> Result<()> {
    let total = dir_entries_size(checkpoint);
    // NF4 shards are about 0.2813 of a 16-bit checkpoint, 8-bit ones half.
    let total = match compression {
        Some(Compression::Bits4) => (total as f64 * 0.2813) as u64,
        Some(Compression::Bits8) => total / 2,
        None => total,
    };
    let existing = saving_root.map_or(0, |r| {
        let dir = saving_path(r, None, compression);
        dir_entries_size(&dir)
    });
    let target = saving_root.unwrap_or(checkpoint);
    let free = fs4::available_space(target).at(target)?;
    if free + existing < total {
        let t = target.display();
        return Err(Error::NotEnoughSpace(format!(
            "Not enough space. Free space under {t}: {}GB. Model total size: {}GB. \
             existing space under {t} assuming can reuse: {}GB. ",
            gib(free),
            gib(total),
            gib(existing)
        )));
    }
    Ok(())
}

/// How `link_or_copy_file` placed a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placed {
    Hardlink,
    Symlink,
    Copy,
}

/// Point `dst` at `src`'s data: a hard link, else a symlink, else a copy.
pub fn link_or_copy_file(src: &Path, dst: &Path) -> Result<Placed> {
    let src = std::fs::canonicalize(src).at(src)?;
    if dst.exists() || dst.is_symlink() {
        std::fs::remove_file(dst).at(dst)?;
    }
    if std::fs::hard_link(&src, dst).is_ok() {
        return Ok(Placed::Hardlink);
    }
    #[cfg(unix)]
    if std::os::unix::fs::symlink(&src, dst).is_ok() {
        return Ok(Placed::Symlink);
    }
    std::fs::copy(&src, dst).at(dst)?;
    Ok(Placed::Copy)
}

/// What a split did, for the log line and the tests.
#[derive(Debug, Default)]
pub struct SplitReport {
    pub saving_path: PathBuf,
    pub layers: Vec<String>,
    pub written: usize,
    pub linked: usize,
    pub already_done: bool,
}

/// The module names of a checkpoint: from its `config.json` when Aeroxide can read it, else the
/// Llama names with `max_layers` from the config.
pub fn layer_names_for(checkpoint: &Path) -> LayerNames {
    if let Ok(cfg) = crate::config::Config::from_file(&checkpoint.join("config.json")) {
        return cfg.module_names;
    }
    let layers = std::fs::read(checkpoint.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_slice::<serde_json::Value>(&t).ok())
        .and_then(|v| {
            v.get("num_hidden_layers")
                .or_else(|| {
                    v.get("text_config")
                        .and_then(|t| t.get("num_hidden_layers"))
                })
                .and_then(serde_json::Value::as_u64)
        })
        .map(|n| n as usize);
    LayerNames {
        max_layers: layers,
        ..LayerNames::default()
    }
}

/// `split_and_save_layers` for an uncompressed safetensors checkpoint.
pub fn split_and_save_layers(
    checkpoint: &Path,
    saving_root: Option<&Path>,
    names: &LayerNames,
    compression: Option<Compression>,
) -> Result<SplitReport> {
    let saving = saving_path(checkpoint, saving_root, compression);
    let index = read_index(checkpoint)?;
    let layers = plan_layers(&index, names)?;
    let mut report = SplitReport {
        saving_path: saving.clone(),
        layers: layers.clone(),
        ..SplitReport::default()
    };

    if saving.exists() && layers.iter().all(|l| layer_saved(&saving, l)) {
        report.already_done = true;
        return Ok(report);
    }

    if names.cpu_resident_marker.is_some() {
        return Err(Error::Unsupported(
            "checkpoints with a cpu_resident_marker (n-gram tables) are not supported yet".into(),
        ));
    }

    // A compressed split rewrites every module; only an uncompressed one can link shards.
    let links = if compression.is_none() {
        passthrough(&index, &layers)
    } else {
        IndexMap::new()
    };
    std::fs::create_dir_all(&saving).at(&saving)?;
    if links.len() < layers.len() {
        check_space(checkpoint, saving_root, compression)?;
    }

    // Keys of each module, in index order.
    let mut owned: IndexMap<&str, Vec<&str>> = IndexMap::new();
    for k in index.keys() {
        if let Some(owner) = layer_owner(k, &layers) {
            owned.entry(owner).or_default().push(k);
        }
    }

    let mut maps: HashMap<String, Mmap> = HashMap::new();
    for layer in &layers {
        if layer_saved(&saving, layer) {
            continue;
        }
        if let Some(file) = links.get(layer) {
            link_or_copy_file(&checkpoint.join(file), &layer_file(&saving, layer))?;
            File::create(done_marker(&saving, layer)).at(done_marker(&saving, layer))?;
            report.linked += 1;
            continue;
        }
        let keys = owned.get(layer.as_str()).cloned().unwrap_or_default();
        for k in &keys {
            let file = &index[*k];
            if !maps.contains_key(file) {
                maps.insert(file.clone(), map_file(&checkpoint.join(file))?);
            }
        }
        let parsed: HashMap<&str, SafeTensors<'_>> = maps
            .iter()
            .map(|(f, m)| {
                SafeTensors::deserialize(m)
                    .map(|st| (f.as_str(), st))
                    .map_err(|e| Error::Checkpoint {
                        path: checkpoint.join(f),
                        message: e.to_string(),
                    })
            })
            .collect::<Result<_>>()?;
        let mut views = Vec::with_capacity(keys.len());
        for k in &keys {
            let file = index[*k].as_str();
            let view = parsed[file].tensor(k).map_err(|e| Error::Checkpoint {
                path: checkpoint.join(file),
                message: format!("{k}: {e}"),
            })?;
            views.push((k.to_string(), view));
        }
        let out = layer_file(&saving, layer);
        let bad = |e: safetensors::SafeTensorError| Error::Checkpoint {
            path: out.clone(),
            message: e.to_string(),
        };
        match compression {
            None => safetensors::serialize_to_file(views, None, &out).map_err(bad)?,
            Some(c) => {
                let owned = compress_views(&views, c)?;
                let views: Vec<(String, TensorView<'_>)> = owned
                    .iter()
                    .map(|(n, dtype, shape, data)| {
                        Ok((n.clone(), TensorView::new(*dtype, shape.clone(), data)?))
                    })
                    .collect::<std::result::Result<_, safetensors::SafeTensorError>>()
                    .map_err(bad)?;
                safetensors::serialize_to_file(views, None, &out).map_err(bad)?;
            }
        }
        File::create(done_marker(&saving, layer)).at(done_marker(&saving, layer))?;
        report.written += 1;

        // Unmap shards no later module reads.
        let pos = layers
            .iter()
            .position(|l| l == layer)
            .unwrap_or(layers.len());
        let still_needed: std::collections::HashSet<&str> = layers[pos + 1..]
            .iter()
            .flat_map(|l| owned.get(l.as_str()).into_iter().flatten())
            .map(|k| index[*k].as_str())
            .collect();
        maps.retain(|f, _| still_needed.contains(f.as_str()));
    }
    Ok(report)
}

type Owned = (String, Dtype, Vec<usize>, Vec<u8>);

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `compress_layer_state_dict`: weights with at least two dimensions become codes plus the tensors
/// AirLLM stores next to them; the rest are kept as they are.
fn compress_views(views: &[(String, TensorView<'_>)], c: Compression) -> Result<Vec<Owned>> {
    let mut out = Vec::new();
    for (name, v) in views {
        let (raw, round) = match v.dtype() {
            Dtype::BF16 => (RawDtype::BF16, Round::BF16),
            Dtype::F16 => (RawDtype::F16, Round::F16),
            Dtype::F32 => (RawDtype::F32, Round::F32),
            _ if v.shape().len() < 2 => {
                out.push((
                    name.clone(),
                    v.dtype(),
                    v.shape().to_vec(),
                    v.data().to_vec(),
                ));
                continue;
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "compressing {name} of dtype {other:?}"
                )));
            }
        };
        if v.shape().len() < 2 {
            out.push((
                name.clone(),
                v.dtype(),
                v.shape().to_vec(),
                v.data().to_vec(),
            ));
            continue;
        }
        let n: usize = v.shape().iter().product();
        let mut values = vec![0f32; n];
        crate::kernels::decode_row(raw, v.data(), &mut values);
        match c {
            Compression::Bits4 => {
                let (packed, absmax) = quant::quantize_nf4(&values);
                // Python's `json.dumps` of bitsandbytes' quant state, separators included.
                let shape: Vec<String> = v.shape().iter().map(usize::to_string).collect();
                let state = format!(
                    "{{\"quant_type\": \"nf4\", \"blocksize\": {}, \"dtype\": \"{}\", \"shape\": [{}]}}",
                    c.blocksize(),
                    round.name(),
                    shape.join(", ")
                );
                out.push((name.clone(), Dtype::U8, vec![packed.len(), 1], packed));
                out.push((
                    format!("{name}.4bit.absmax"),
                    Dtype::F32,
                    vec![absmax.len()],
                    f32_bytes(&absmax),
                ));
                out.push((
                    format!("{name}.4bit.quant_map"),
                    Dtype::F32,
                    vec![16],
                    f32_bytes(quant::nf4_code()),
                ));
                let sb = state.into_bytes();
                out.push((
                    format!("{name}.4bit.quant_state.bitsandbytes__nf4"),
                    Dtype::U8,
                    vec![sb.len()],
                    sb,
                ));
            }
            Compression::Bits8 => {
                let (codes, absmax) = quant::quantize_8bit(&values);
                out.push((name.clone(), Dtype::U8, v.shape().to_vec(), codes));
                out.push((
                    format!("{name}.8bit.absmax"),
                    Dtype::F32,
                    vec![absmax.len()],
                    f32_bytes(&absmax),
                ));
                out.push((
                    format!("{name}.8bit.code"),
                    Dtype::F32,
                    vec![256],
                    f32_bytes(quant::dynamic_8bit_code()),
                ));
            }
        }
    }
    Ok(out)
}

/// A local checkpoint directory, or a Hugging Face repo id downloaded to the cache.
pub fn resolve_checkpoint(model: &str) -> Result<PathBuf> {
    let local = Path::new(model);
    let weight_files = [
        "pytorch_model.bin.index.json",
        "model.safetensors.index.json",
        "model.safetensors",
        "pytorch_model.bin",
    ];
    if local.exists() {
        if weight_files.iter().any(|f| local.join(f).exists()) {
            return Ok(local.to_path_buf());
        }
        eprintln!(
            "Found local directory in {model}, but didn't find downloaded model. Try using {model} as a HF repo..."
        );
    }
    let (owner, name) = model.split_once('/').ok_or_else(|| {
        Error::Download(format!(
            "{model} is neither a local checkpoint nor an owner/name repo id"
        ))
    })?;
    let client = hf_hub::HFClientSync::new().map_err(|e| Error::Download(e.to_string()))?;
    let repo = client.model(owner, name);
    let path = repo
        .snapshot_download()
        .allow_patterns(vec![
            "*.json".into(),
            "*.safetensors".into(),
            "*.txt".into(),
            "*.model".into(),
            "*.tiktoken".into(),
        ])
        .send()
        .map_err(|e| Error::Download(e.to_string()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_shard(path: &Path, tensors: &[(&str, Vec<f32>)]) {
        let bytes: Vec<(String, Vec<u8>, usize)> = tensors
            .iter()
            .map(|(n, v)| {
                (
                    n.to_string(),
                    v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    v.len(),
                )
            })
            .collect();
        let views: Vec<(String, TensorView<'_>)> = bytes
            .iter()
            .map(|(n, b, len)| {
                (
                    n.clone(),
                    TensorView::new(Dtype::F32, vec![*len], b).unwrap(),
                )
            })
            .collect();
        safetensors::serialize_to_file(views, None, path).unwrap();
    }

    #[test]
    fn splits_sharded_checkpoint_and_links_single_module_shards() {
        let dir = tempfile::tempdir().unwrap();
        let ck = dir.path();
        write_shard(
            &ck.join("model-00001-of-00003.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![1.0, 2.0]),
                ("model.layers.0.a", vec![3.0]),
            ],
        );
        write_shard(
            &ck.join("model-00002-of-00003.safetensors"),
            &[
                ("model.layers.0.b", vec![4.0]),
                ("model.layers.1.a", vec![5.0]),
            ],
        );
        write_shard(
            &ck.join("model-00003-of-00003.safetensors"),
            &[("model.norm.weight", vec![6.0])],
        );
        let index = serde_json::json!({"weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
            "model.layers.0.a": "model-00001-of-00003.safetensors",
            "model.layers.0.b": "model-00002-of-00003.safetensors",
            "model.layers.1.a": "model-00002-of-00003.safetensors",
            "model.norm.weight": "model-00003-of-00003.safetensors"}});
        std::fs::write(ck.join("model.safetensors.index.json"), index.to_string()).unwrap();

        let r = split_and_save_layers(ck, None, &LayerNames::default(), None).unwrap();
        assert_eq!(r.layers.len(), 4);
        assert_eq!((r.written, r.linked), (3, 1));
        let l0 = std::fs::read(layer_file(&r.saving_path, "model.layers.0.")).unwrap();
        let st = SafeTensors::deserialize(&l0).unwrap();
        let mut names = st.names();
        names.sort();
        assert_eq!(names, ["model.layers.0.a", "model.layers.0.b"]);
        assert_eq!(
            st.tensor("model.layers.0.b").unwrap().data(),
            4.0f32.to_le_bytes()
        );

        let again = split_and_save_layers(ck, None, &LayerNames::default(), None).unwrap();
        assert!(again.already_done);
    }

    #[test]
    fn missing_weights_raise_file_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let err = read_index(dir.path()).unwrap_err();
        assert!(
            err.to_string()
                .starts_with("FileNotFoundError: No model weights found")
        );
    }
}
