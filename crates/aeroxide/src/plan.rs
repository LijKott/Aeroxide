//! Which module owns each checkpoint tensor, and in which order the modules are split.
//!
//! Port of the planning half of `split_and_save_layers` in `airllm/utils.py`, plus its helpers
//! `layer_owner` and `cpu_resident_module_names`. The two helpers were first ported value for value
//! with rust-anything and passed its gate against 202 recorded calls of the original; the tests at
//! the bottom of this file replay that recording (`tests/data/split_plan_cases.jsonl`).

use indexmap::IndexMap;

use crate::error::{Error, Result};

/// Module names of one architecture (`layer_names_dict` in AirLLM).
#[derive(Clone, Debug)]
pub struct LayerNames {
    pub embed: String,
    pub layer_prefix: String,
    pub norm: String,
    pub lm_head: String,
    /// Extra modules loaded once and kept resident (a vision tower, extra norms).
    pub resident: Vec<String>,
    /// Modules kept on the CPU.
    pub cpu_resident: Vec<String>,
    /// A substring that marks CPU-resident tables inside other modules.
    pub cpu_resident_marker: Option<String>,
    /// Decoder layers the model has (`num_hidden_layers`). Checkpoint layers past it, such as
    /// DeepSeek-V3's multi-token-prediction layer that transformers ignores, are not split.
    pub max_layers: Option<usize>,
}

impl Default for LayerNames {
    fn default() -> Self {
        Self {
            embed: "model.embed_tokens".into(),
            layer_prefix: "model.layers".into(),
            norm: "model.norm".into(),
            lm_head: "lm_head".into(),
            resident: Vec::new(),
            cpu_resident: Vec::new(),
            cpu_resident_marker: None,
            max_layers: None,
        }
    }
}

/// The longest prefix of `key` among `prefixes`; the first of equal length wins.
pub fn layer_owner<'a, S: AsRef<str>>(key: &str, prefixes: &'a [S]) -> Option<&'a str> {
    let mut owner: Option<&str> = None;
    for p in prefixes {
        let p = p.as_ref();
        if key.starts_with(p) && owner.is_none_or(|o| p.chars().count() > o.chars().count()) {
            owner = Some(p);
        }
    }
    owner
}

/// `cpu_resident` followed by every distinct `key[..end of marker]` found in `index_keys`.
pub fn cpu_resident_module_names<'a>(
    names: &LayerNames,
    index_keys: impl IntoIterator<Item = &'a str>,
) -> Vec<String> {
    let mut out = names.cpu_resident.clone();
    let Some(marker) = names
        .cpu_resident_marker
        .as_deref()
        .filter(|m| !m.is_empty())
    else {
        return out;
    };
    let mut found: Vec<String> = Vec::new();
    for key in index_keys {
        let Some(pos) = key.find(marker) else {
            continue;
        };
        let prefix = &key[..pos + marker.len()];
        if !out.iter().any(|n| n == prefix) && !found.iter().any(|n| n == prefix) {
            found.push(prefix.to_string());
        }
    }
    out.extend(found);
    out
}

/// Python's `int(s)` for the strings a checkpoint index holds.
fn py_int(s: &str) -> Result<i64> {
    let t = s.trim();
    let digits = t.replace('_', "");
    let valid = !t.is_empty()
        && !t.starts_with('_')
        && !t.ends_with('_')
        && !t.contains("__")
        && digits
            .strip_prefix(['+', '-'])
            .unwrap_or(&digits)
            .chars()
            .all(|c| c.is_ascii_digit())
        && digits.trim_start_matches(['+', '-']).chars().count() > 0;
    if !valid {
        return Err(Error::Value(format!(
            "invalid literal for int() with base 10: '{s}'"
        )));
    }
    digits
        .parse::<i64>()
        .map_err(|_| Error::Value(format!("invalid literal for int() with base 10: '{s}'")))
}

/// The shard number of a file named like `model-00002-of-00004.safetensors`, when it has one.
pub fn shard_number(file: &str) -> Option<Result<i64>> {
    let mut parts = file.split('-');
    parts.next();
    parts.next().map(py_int)
}

/// The split plan: module prefixes (each ending in `.`), in the order they are written.
pub fn plan_layers(index: &IndexMap<String, String>, names: &LayerNames) -> Result<Vec<String>> {
    // n_layers counts distinct `int(k[len(prefix):].split('.')[1])` over keys containing prefix.
    let prefix = &names.layer_prefix;
    let mut ids = std::collections::BTreeSet::new();
    for k in index.keys().filter(|k| k.contains(prefix.as_str())) {
        let rest: String = k.chars().skip(prefix.chars().count()).collect();
        let part = rest
            .split('.')
            .nth(1)
            .ok_or_else(|| Error::Index("list index out of range".to_string()))?;
        ids.insert(py_int(part)?);
    }
    let n_layers = ids.len().min(names.max_layers.unwrap_or(usize::MAX));

    let mut layers: Vec<String> = Vec::with_capacity(n_layers + 4);
    layers.push(names.embed.clone());
    layers.extend((0..n_layers).map(|i| format!("{prefix}.{i}")));
    layers.push(names.norm.clone());
    layers.push(names.lm_head.clone());
    layers.extend(names.resident.iter().cloned());
    layers.extend(cpu_resident_module_names(
        names,
        index.keys().map(String::as_str),
    ));
    let layers: Vec<String> = layers.into_iter().map(|l| l + ".").collect();

    // Drop modules with no weights (tied lm_head), and modules that own no key.
    let layers: Vec<String> = layers
        .into_iter()
        .filter(|l| index.keys().any(|k| k.starts_with(l.as_str())))
        .collect();
    let owned: std::collections::HashSet<&str> = index
        .keys()
        .filter_map(|k| layer_owner(k, &layers))
        .collect();
    let mut layers: Vec<String> = layers
        .iter()
        .filter(|l| owned.contains(l.as_str()))
        .cloned()
        .collect();

    // Ascending last shard; for a tie, the longer prefix first. Stable, like Python's sort.
    let mut keyed = Vec::with_capacity(layers.len());
    for l in layers.drain(..) {
        let mut last = -1i64;
        for (k, v) in index {
            if k.starts_with(l.as_str())
                && let Some(n) = shard_number(v)
            {
                last = last.max(n?);
            }
        }
        keyed.push((last, l));
    }
    keyed.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.chars().count().cmp(&a.1.chars().count()))
    });
    Ok(keyed.into_iter().map(|(_, l)| l).collect())
}

/// Modules stored alone in one shard of a safetensors checkpoint: linked, not copied.
pub fn passthrough(
    index: &IndexMap<String, String>,
    layers: &[String],
) -> IndexMap<String, String> {
    let mut shard_contents: IndexMap<&str, Vec<&str>> = IndexMap::new();
    for (k, v) in index {
        shard_contents
            .entry(v.as_str())
            .or_default()
            .push(k.as_str());
    }
    let mut out = IndexMap::new();
    for layer in layers {
        let mut files = index
            .iter()
            .filter(|(k, _)| k.starts_with(layer.as_str()))
            .map(|(_, v)| v.as_str());
        let Some(first) = files.next() else { continue };
        if files.any(|f| f != first) {
            continue;
        }
        if shard_contents[first]
            .iter()
            .all(|k| k.starts_with(layer.as_str()))
        {
            out.insert(layer.clone(), first.to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn idx(pairs: &[(&str, &str)]) -> IndexMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn plans_a_sharded_llama() {
        let index = idx(&[
            (
                "model.embed_tokens.weight",
                "model-00001-of-00002.safetensors",
            ),
            ("model.layers.0.mlp.w", "model-00001-of-00002.safetensors"),
            ("model.layers.1.mlp.w", "model-00002-of-00002.safetensors"),
            ("model.layers.1.attn.w", "model-00001-of-00002.safetensors"),
            ("model.norm.weight", "model-00002-of-00002.safetensors"),
        ]);
        let layers = plan_layers(&index, &LayerNames::default()).unwrap();
        assert_eq!(
            layers,
            [
                "model.embed_tokens.",
                "model.layers.0.",
                "model.layers.1.",
                "model.norm."
            ]
        );
        let p = passthrough(&index, &layers);
        assert!(p.is_empty());
    }

    #[test]
    fn bad_shard_names_raise_like_python() {
        let index = idx(&[("model.layers.0.w", "my-model.safetensors")]);
        let err = plan_layers(&index, &LayerNames::default()).unwrap_err();
        assert!(err.to_string().contains("invalid literal for int()"));
    }

    /// Replays the rust-anything recording of the original helpers on the typed versions,
    /// for every case whose arguments are plain strings and lists of strings.
    #[test]
    fn matches_the_recorded_original() {
        let cases = include_str!("../tests/data/split_plan_cases.jsonl");
        let mut checked = 0;
        for line in cases.lines() {
            let case: Value = serde_json::from_str(line).unwrap();
            let args = case["args"].as_array().unwrap();
            let strs = |v: &Value| -> Option<Vec<String>> {
                v.as_array()?
                    .iter()
                    .map(|s| s.as_str().map(str::to_string))
                    .collect()
            };
            match case["fn"].as_str().unwrap() {
                "layer_owner" => {
                    let (Some(key), Some(prefixes)) = (args[0].as_str(), strs(&args[1])) else {
                        continue;
                    };
                    let got = layer_owner(key, &prefixes);
                    assert_eq!(
                        got.map(Value::from).unwrap_or(Value::Null),
                        case["ok"],
                        "{line}"
                    );
                    checked += 1;
                }
                "cpu_resident_module_names" => {
                    let Some(obj) = args[0].as_object() else {
                        continue;
                    };
                    if obj.keys().any(|k| k.starts_with('$')) {
                        continue;
                    }
                    let resident = match obj.get("cpu_resident") {
                        None => Some(Vec::new()),
                        Some(v) => strs(v),
                    };
                    let marker = match obj.get("cpu_resident_marker") {
                        None | Some(Value::Null) => Some(None),
                        Some(Value::String(s)) => Some(Some(s.clone())),
                        _ => None,
                    };
                    let (Some(resident), Some(marker)) = (resident, marker) else {
                        continue;
                    };
                    let keys = if marker.as_deref().is_some_and(|m| !m.is_empty()) {
                        match strs(&args[1]) {
                            Some(k) => k,
                            None => continue,
                        }
                    } else {
                        Vec::new()
                    };
                    let names = LayerNames {
                        cpu_resident: resident,
                        cpu_resident_marker: marker,
                        ..LayerNames::default()
                    };
                    let got = cpu_resident_module_names(&names, keys.iter().map(String::as_str));
                    assert_eq!(Value::from(got), case["ok"], "{line}");
                    checked += 1;
                }
                _ => {}
            }
        }
        assert!(checked >= 15, "only {checked} recorded cases were typed");
    }
}
