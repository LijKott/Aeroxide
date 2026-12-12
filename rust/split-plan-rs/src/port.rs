//! The Rust port of the pure helpers of `airllm/utils.py`: `cpu_resident_module_names` and
//! `layer_owner`, which decide which module each checkpoint tensor belongs to when a model is
//! split into one file per layer.
//!
//! Both functions are untyped in the original, so they take recorded Python values. The small
//! `Py` model below reproduces the parts of Python's semantics they reach: iteration,
//! `str.startswith`, `str.find`, slicing by code point, `len`, truthiness and `==`.

#![forbid(unsafe_code)]

use serde_json::{Map, Value, json};

/// A Python value, as far as these two functions can observe it.
#[derive(Clone, Debug)]
enum Py {
    None,
    Bool(bool),
    Int(Value),
    Float(f64),
    /// A `str`, as code points (lone surrogates included).
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Set(Vec<Value>),
    /// A `dict`: its keys, in order.
    Dict(Vec<Value>),
    Path(String),
    Other(&'static str),
}

fn marker<'a>(o: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    if o.len() == 1 { o.get(name) } else { None }
}

fn units_to_codepoints(units: &[u16]) -> Vec<u32> {
    let mut out = Vec::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        let u = u32::from(units[i]);
        if (0xD800..0xDC00).contains(&u) && i + 1 < units.len() {
            let l = u32::from(units[i + 1]);
            if (0xDC00..0xE000).contains(&l) {
                out.push(0x10000 + ((u - 0xD800) << 10) + (l - 0xDC00));
                i += 2;
                continue;
            }
        }
        out.push(u);
        i += 1;
    }
    out
}

fn arr(v: &Value) -> Vec<Value> {
    v.as_array().cloned().unwrap_or_default()
}

fn py(v: &Value) -> Py {
    match v {
        Value::Null => Py::None,
        Value::Bool(b) => Py::Bool(*b),
        Value::Number(n) => {
            if n.is_f64() {
                Py::Float(n.as_f64().unwrap_or(f64::NAN))
            } else {
                Py::Int(v.clone())
            }
        }
        Value::String(s) => Py::Str(s.chars().map(u32::from).collect()),
        Value::Array(a) => Py::List(a.clone()),
        Value::Object(o) => {
            if let Some(t) = marker(o, "$tuple") {
                Py::Tuple(arr(t))
            } else if let Some(t) = marker(o, "$set") {
                Py::Set(arr(t))
            } else if let Some(t) = marker(o, "$frozenset") {
                Py::Set(arr(t))
            } else if let Some(t) = marker(o, "$bytes") {
                Py::Bytes(
                    arr(t)
                        .iter()
                        .map(|b| u8::try_from(b.as_u64().unwrap_or(0)).unwrap_or(0))
                        .collect(),
                )
            } else if let Some(t) = marker(o, "$utf16") {
                let units: Vec<u16> = arr(t)
                    .iter()
                    .map(|u| u16::try_from(u.as_u64().unwrap_or(0)).unwrap_or(0))
                    .collect();
                Py::Str(units_to_codepoints(&units))
            } else if let Some(t) = marker(o, "$codepoints") {
                Py::Str(
                    arr(t)
                        .iter()
                        .map(|c| u32::try_from(c.as_u64().unwrap_or(0)).unwrap_or(0))
                        .collect(),
                )
            } else if marker(o, "$int").is_some() {
                Py::Int(v.clone())
            } else if let Some(t) = marker(o, "$num") {
                Py::Float(match t.as_str() {
                    Some("NaN") => f64::NAN,
                    Some("Infinity") => f64::INFINITY,
                    Some("-Infinity") => f64::NEG_INFINITY,
                    _ => -0.0,
                })
            } else if let Some(t) = marker(o, "$path") {
                Py::Path(t.as_str().unwrap_or_default().to_string())
            } else if let Some(t) = marker(o, "$dict") {
                Py::Dict(
                    arr(t)
                        .iter()
                        .map(|kv| kv.get(0).cloned().unwrap_or(Value::Null))
                        .collect(),
                )
            } else if let Some(Value::Object(inner)) = marker(o, "$object") {
                Py::Dict(inner.keys().map(|k| Value::String(k.clone())).collect())
            } else if o.len() == 1 && o.keys().all(|k| k.starts_with('$')) {
                Py::Other("object")
            } else {
                Py::Dict(o.keys().map(|k| Value::String(k.clone())).collect())
            }
        }
    }
}

fn type_name(p: &Py) -> &'static str {
    match p {
        Py::None => "NoneType",
        Py::Bool(_) => "bool",
        Py::Int(_) => "int",
        Py::Float(_) => "float",
        Py::Str(_) => "str",
        Py::Bytes(_) => "bytes",
        Py::List(_) => "list",
        Py::Tuple(_) => "tuple",
        Py::Set(_) => "set",
        Py::Dict(_) => "dict",
        Py::Path(_) => "PosixPath",
        Py::Other(n) => n,
    }
}

/// A `str` value back to its recorded form.
fn str_value(cps: &[u32]) -> Value {
    let valid: Option<String> = cps.iter().map(|&c| char::from_u32(c)).collect();
    if let Some(s) = valid {
        return Value::String(s);
    }
    let paired = cps
        .windows(2)
        .any(|w| (0xD800..0xDC00).contains(&w[0]) && (0xDC00..0xE000).contains(&w[1]));
    if paired {
        return json!({ "$codepoints": cps });
    }
    let mut units: Vec<u32> = Vec::with_capacity(cps.len());
    for &c in cps {
        if c >= 0x10000 {
            let v = c - 0x10000;
            units.push(0xD800 + (v >> 10));
            units.push(0xDC00 + (v & 0x3FF));
        } else {
            units.push(c);
        }
    }
    json!({ "$utf16": units })
}

/// `iter(v)`, as a list of the values it yields.
fn iterate(v: &Value) -> Result<Vec<Value>, String> {
    match py(v) {
        Py::List(a) | Py::Tuple(a) | Py::Set(a) | Py::Dict(a) => Ok(a),
        Py::Str(cps) => Ok(cps.iter().map(|&c| str_value(&[c])).collect()),
        Py::Bytes(b) => Ok(b.iter().map(|&x| json!(x)).collect()),
        other => Err(format!(
            "TypeError: '{}' object is not iterable",
            type_name(&other)
        )),
    }
}

fn truthy(v: &Value) -> bool {
    match py(v) {
        Py::None => false,
        Py::Bool(b) => b,
        Py::Int(n) => match n.as_i64() {
            Some(i) => i != 0,
            None => n.as_u64().is_none_or(|u| u != 0),
        },
        Py::Float(f) => f != 0.0,
        Py::Str(s) => !s.is_empty(),
        Py::Bytes(b) => !b.is_empty(),
        Py::List(a) | Py::Tuple(a) | Py::Set(a) | Py::Dict(a) => !a.is_empty(),
        Py::Path(_) | Py::Other(_) => true,
    }
}

fn number(p: &Py) -> Option<f64> {
    match p {
        Py::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Py::Int(n) => n.as_f64(),
        Py::Float(f) => Some(*f),
        _ => None,
    }
}

/// Python `==`.
fn py_eq(a: &Value, b: &Value) -> bool {
    let (pa, pb) = (py(a), py(b));
    match (&pa, &pb) {
        (Py::Int(x), Py::Int(y)) => x == y,
        _ if number(&pa).is_some() && number(&pb).is_some() => number(&pa) == number(&pb),
        (Py::None, Py::None) => true,
        (Py::Str(x), Py::Str(y)) => x == y,
        (Py::Bytes(x), Py::Bytes(y)) => x == y,
        (Py::Path(x), Py::Path(y)) => x == y,
        (Py::List(x), Py::List(y)) | (Py::Tuple(x), Py::Tuple(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q))
        }
        (Py::Set(x), Py::Set(y)) => {
            x.len() == y.len() && x.iter().all(|p| y.iter().any(|q| py_eq(p, q)))
        }
        (Py::Dict(_), Py::Dict(_)) => a == b,
        _ => false,
    }
}

/// `str.startswith(prefix)` / `bytes.startswith(prefix)`, for one prefix that is not a tuple.
fn starts_with_one(key: &Py, prefix: &Py, tuple: bool) -> Result<bool, String> {
    match (key, prefix) {
        (Py::Str(k), Py::Str(p)) => Ok(k.starts_with(p)),
        (Py::Bytes(k), Py::Bytes(p)) => Ok(k.starts_with(p)),
        (Py::Str(_), other) => Err(if tuple {
            format!(
                "TypeError: tuple for startswith must only contain str, not {}",
                type_name(other)
            )
        } else {
            format!(
                "TypeError: startswith first arg must be str or a tuple of str, not {}",
                type_name(other)
            )
        }),
        (_, other) => Err(if tuple {
            format!(
                "TypeError: a bytes-like object is required, not '{}'",
                type_name(other)
            )
        } else {
            format!(
                "TypeError: startswith first arg must be bytes or a tuple of bytes, not {}",
                type_name(other)
            )
        }),
    }
}

fn starts_with(key: &Py, prefix: &Value) -> Result<bool, String> {
    if !matches!(key, Py::Str(_) | Py::Bytes(_)) {
        return Err(format!(
            "AttributeError: '{}' object has no attribute 'startswith'",
            type_name(key)
        ));
    }
    match py(prefix) {
        Py::Tuple(items) => {
            for item in &items {
                if starts_with_one(key, &py(item), true)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        other => starts_with_one(key, &other, false),
    }
}

/// `len(v)` for the values `layer_owner` measures: a matched prefix (a `str`, `bytes` or tuple).
fn py_len(v: &Value) -> usize {
    match py(v) {
        Py::Str(s) => s.len(),
        Py::Bytes(b) => b.len(),
        Py::Tuple(a) => a.len(),
        _ => 0,
    }
}

/// `dict.get(name, default)` on a recorded dict.
fn dict_get(d: &Value, name: &str) -> Result<Option<Value>, String> {
    let p = py(d);
    match (&p, d) {
        (Py::Dict(_), Value::Object(o)) => {
            if let Some(Value::Object(inner)) = marker(o, "$object") {
                Ok(inner.get(name).cloned())
            } else if let Some(pairs) = marker(o, "$dict") {
                Ok(arr(pairs).iter().find_map(|kv| {
                    (kv.get(0) == Some(&Value::String(name.to_string())))
                        .then(|| kv.get(1).cloned().unwrap_or(Value::Null))
                }))
            } else {
                Ok(o.get(name).cloned())
            }
        }
        _ => Err(format!(
            "AttributeError: '{}' object has no attribute 'get'",
            type_name(&p)
        )),
    }
}

/// `key.find(sub)`, then `key[:pos + len(sub)]`; `None` when `sub` is not in `key`.
fn find_prefix(key: &Value, sub: &Value) -> Result<Option<Value>, String> {
    match (py(key), py(sub)) {
        (Py::Str(k), Py::Str(s)) => Ok(find(&k, &s).map(|pos| str_value(&k[..pos + s.len()]))),
        (Py::Str(_), other) => Err(format!(
            "TypeError: find() argument 1 must be str, not {}",
            type_name(&other)
        )),
        (Py::Bytes(k), Py::Bytes(s)) => {
            Ok(find(&k, &s).map(|pos| bytes_value(&k[..pos + s.len()])))
        }
        (Py::Bytes(k), sub_p @ (Py::Int(_) | Py::Bool(_))) => {
            let n = number(&sub_p).unwrap_or(-1.0);
            if !(0.0..=255.0).contains(&n) {
                return Err("ValueError: byte must be in range(0, 256)".to_string());
            }
            // Python's `bytes.find(int)` then slices up to `pos + len(marker)`, and `len(int)`
            // raises: only reached when the byte is present.
            match k.iter().position(|&b| f64::from(b) == n) {
                Some(_) => Err(format!(
                    "TypeError: object of type '{}' has no len()",
                    type_name(&sub_p)
                )),
                None => Ok(None),
            }
        }
        (Py::Bytes(_), other) => Err(format!(
            "TypeError: argument should be integer or bytes-like object, not '{}'",
            type_name(&other)
        )),
        (other, _) => Err(format!(
            "AttributeError: '{}' object has no attribute 'find'",
            type_name(&other)
        )),
    }
}

fn find<T: PartialEq>(hay: &[T], needle: &[T]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn bytes_value(b: &[u8]) -> Value {
    json!({ "$bytes": b })
}

/// Port of `cpu_resident_module_names` (`airllm/utils.py:405`).
pub fn cpu_resident_module_names(
    layer_names: serde_json::Value,
    index_keys: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let resident = dict_get(&layer_names, "cpu_resident")?.unwrap_or_else(|| json!([]));
    let mut names = iterate(&resident)?;
    let marker_value = dict_get(&layer_names, "cpu_resident_marker")?.unwrap_or(Value::Null);
    if truthy(&marker_value) {
        let mut found: Vec<Value> = Vec::new();
        for key in iterate(&index_keys)? {
            let Some(prefix) = find_prefix(&key, &marker_value)? else {
                continue;
            };
            let in_names = names.iter().any(|n| py_eq(n, &prefix));
            let in_found = found.iter().any(|n| py_eq(n, &prefix));
            if !in_names && !in_found {
                found.push(prefix);
            }
        }
        names.extend(found);
    }
    Ok(Value::Array(names))
}

/// Port of `layer_owner` (`airllm/utils.py:426`).
pub fn layer_owner(
    key: serde_json::Value,
    layer_prefixes: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let key_p = py(&key);
    let mut owner: Option<Value> = None;
    for prefix in iterate(&layer_prefixes)? {
        if starts_with(&key_p, &prefix)?
            && owner.as_ref().is_none_or(|o| py_len(&prefix) > py_len(o))
        {
            owner = Some(prefix);
        }
    }
    Ok(owner.unwrap_or(Value::Null))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_prefix_wins() {
        let prefixes = json!(["model.layers.1.", "model.layers.1.ple.", "model.norm."]);
        assert_eq!(
            layer_owner(json!("model.layers.1.ple.w"), prefixes.clone()).unwrap(),
            json!("model.layers.1.ple.")
        );
        assert_eq!(
            layer_owner(json!("model.layers.1.mlp.w"), prefixes.clone()).unwrap(),
            json!("model.layers.1.")
        );
        assert_eq!(
            layer_owner(json!("lm_head.w"), prefixes).unwrap(),
            Value::Null
        );
    }

    #[test]
    fn non_iterable_prefixes_raise() {
        assert!(
            layer_owner(json!("a"), json!(3))
                .unwrap_err()
                .starts_with("TypeError")
        );
        assert!(
            layer_owner(json!(3), json!(["a"]))
                .unwrap_err()
                .starts_with("AttributeError")
        );
        assert_eq!(layer_owner(json!(3), json!([])).unwrap(), Value::Null);
    }

    #[test]
    fn marker_prefixes_are_found_once() {
        let names = json!({"cpu_resident": ["x."], "cpu_resident_marker": ".ple"});
        let keys = json!(["m.l.3.ple.w", "m.l.3.ple.b", "m.l.4.attn", "x."]);
        assert_eq!(
            cpu_resident_module_names(names, keys).unwrap(),
            json!(["x.", "m.l.3.ple"])
        );
    }

    #[test]
    fn no_marker_skips_keys() {
        let names = json!({"cpu_resident": "ab"});
        assert_eq!(
            cpu_resident_module_names(names, json!(5)).unwrap(),
            json!(["a", "b"])
        );
        assert!(
            cpu_resident_module_names(json!([]), json!([]))
                .unwrap_err()
                .starts_with("AttributeError")
        );
    }
}
