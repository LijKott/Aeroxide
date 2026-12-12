//! Picking the next token, as transformers' `generate` does for AirLLM.
//!
//! The settings come from the model's `generation_config.json` (a blank config when there is
//! none, as in AirLLM: then there is no end-of-sequence token). The logits go through the same
//! processors in the same order: repetition penalty, no-repeat n-grams, minimum length, suppressed
//! tokens; then, when sampling, temperature, top-k and top-p. Settings that turn on a processor
//! Aeroxide does not implement are refused rather than ignored.

use std::path::Path;

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::Value;

use crate::error::{Error, Result};

/// The fields of `generation_config.json` that `generate` reads, with transformers' defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationConfig {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub no_repeat_ngram_size: usize,
    pub min_length: usize,
    pub min_new_tokens: usize,
    pub max_length: usize,
    pub max_new_tokens: Option<usize>,
    pub suppress_tokens: Vec<u32>,
    pub begin_suppress_tokens: Vec<u32>,
    pub eos_token_ids: Vec<u32>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            do_sample: false,
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.0,
            no_repeat_ngram_size: 0,
            min_length: 0,
            min_new_tokens: 0,
            max_length: 20,
            max_new_tokens: None,
            suppress_tokens: Vec::new(),
            begin_suppress_tokens: Vec::new(),
            eos_token_ids: Vec::new(),
        }
    }
}

fn ids(v: Option<&Value>) -> Vec<u32> {
    match v {
        Some(Value::Number(n)) => n.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|n| n.as_u64().map(|n| n as u32))
            .collect(),
        _ => Vec::new(),
    }
}

/// Settings whose processor Aeroxide does not implement, with the value that leaves it off.
const NOT_IMPLEMENTED: &[(&str, Option<f64>)] = &[
    ("bad_words_ids", None),
    ("sequence_bias", None),
    ("forced_bos_token_id", None),
    ("forced_eos_token_id", None),
    ("exponential_decay_length_penalty", None),
    ("min_p", None),
    ("top_h", None),
    ("watermarking_config", None),
    ("typical_p", Some(1.0)),
    ("epsilon_cutoff", Some(0.0)),
    ("eta_cutoff", Some(0.0)),
    ("num_beams", Some(1.0)),
    ("num_return_sequences", Some(1.0)),
    ("guidance_scale", Some(1.0)),
    ("penalty_alpha", None),
];

impl GenerationConfig {
    /// `GenerationConfig.from_pretrained(path)`, or the blank config when the file is missing.
    pub fn from_dir(model_path: &Path) -> Result<Self> {
        let path = model_path.join("generation_config.json");
        let Ok(text) = std::fs::read(&path) else {
            return Ok(Self::default());
        };
        Self::from_value(&serde_json::from_slice(&text)?)
    }

    pub fn from_value(v: &Value) -> Result<Self> {
        for (key, off) in NOT_IMPLEMENTED {
            let set = match (v.get(*key), off) {
                (None | Some(Value::Null), _) => false,
                (Some(Value::Bool(false)), _) => false,
                (Some(x), Some(off)) => x.as_f64() != Some(*off),
                (Some(_), None) => true,
            };
            if set {
                return Err(Error::Unsupported(format!(
                    "generation_config.json sets `{key}`, which Aeroxide does not implement"
                )));
            }
        }
        for key in ["remove_invalid_values", "renormalize_logits"] {
            if v.get(key).and_then(Value::as_bool) == Some(true) {
                return Err(Error::Unsupported(format!(
                    "generation_config.json sets `{key}`, which Aeroxide does not implement"
                )));
            }
        }
        let d = Self::default();
        let f = |k: &str, def: f32| v.get(k).and_then(Value::as_f64).map_or(def, |x| x as f32);
        let u = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        Ok(Self {
            do_sample: v
                .get("do_sample")
                .and_then(Value::as_bool)
                .unwrap_or(d.do_sample),
            temperature: f("temperature", d.temperature),
            top_k: u("top_k").unwrap_or(d.top_k),
            top_p: f("top_p", d.top_p),
            repetition_penalty: f("repetition_penalty", d.repetition_penalty),
            no_repeat_ngram_size: u("no_repeat_ngram_size").unwrap_or(0),
            min_length: u("min_length").unwrap_or(0),
            min_new_tokens: u("min_new_tokens").unwrap_or(0),
            max_length: u("max_length").unwrap_or(d.max_length),
            max_new_tokens: u("max_new_tokens"),
            suppress_tokens: ids(v.get("suppress_tokens")),
            begin_suppress_tokens: ids(v.get("begin_suppress_tokens")),
            eos_token_ids: ids(v.get("eos_token_id")),
        })
    }

    /// How many tokens `generate` makes after a prompt of `prompt_len`: `max_new_tokens`, or
    /// `max_length` counting the prompt; transformers always makes at least one.
    pub fn new_tokens(&self, prompt_len: usize) -> usize {
        self.max_new_tokens
            .unwrap_or_else(|| self.max_length.saturating_sub(prompt_len))
            .max(1)
    }

    /// The checks transformers makes when it builds the processors.
    pub fn validate(&self) -> Result<()> {
        let p = self.repetition_penalty;
        if p != 1.0 && !positive(p) {
            return Err(Error::Value(format!(
                "`penalty` has to be a strictly positive float, but is {p}"
            )));
        }
        if self.do_sample {
            let t = self.temperature;
            if !positive(t) {
                let mut msg = format!(
                    "`temperature` (={t}) has to be a strictly positive float, otherwise your next token scores will be invalid."
                );
                if t == 0.0 {
                    msg +=
                        " If you're looking for greedy decoding strategies, set `do_sample=False`.";
                }
                return Err(Error::Value(msg));
            }
            let tp = self.top_p;
            if tp < 1.0 && !positive(tp) {
                return Err(Error::Value(format!(
                    "`top_p` has to be a float > 0 and < 1, but is {tp}"
                )));
            }
        }
        Ok(())
    }
}

/// `x > 0`, false for NaN (as Python's `not (x > 0)` rejects it).
fn positive(x: f32) -> bool {
    x.partial_cmp(&0.0) == Some(std::cmp::Ordering::Greater)
}

/// `RepetitionPenaltyLogitsProcessor`: every token already in the context is made less likely.
pub fn apply_repetition_penalty(scores: &mut [f32], context: &[u32], penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    let mut seen = vec![false; scores.len()];
    for &id in context {
        let i = id as usize;
        if i < scores.len() && !seen[i] {
            seen[i] = true;
            let s = scores[i];
            scores[i] = if s < 0.0 { s * penalty } else { s / penalty };
        }
    }
}

/// `NoRepeatNGramLogitsProcessor`: ban each token that would repeat an n-gram of the context.
fn no_repeat_ngram(scores: &mut [f32], context: &[u32], n: usize) {
    let len = context.len();
    if n == 0 || len < n {
        return;
    }
    let prefix = &context[len + 1 - n..];
    for i in 0..=len - n {
        if &context[i..i + n - 1] == prefix {
            let banned = context[i + n - 1] as usize;
            if banned < scores.len() {
                scores[banned] = f32::NEG_INFINITY;
            }
        }
    }
}

fn suppress(scores: &mut [f32], ids: &[u32]) {
    for &id in ids {
        if let Some(s) = scores.get_mut(id as usize) {
            *s = f32::NEG_INFINITY;
        }
    }
}

/// `TopKLogitsWarper`: keep scores at least the k-th largest (ties included).
fn top_k(scores: &mut [f32], k: usize) {
    if k == 0 || k >= scores.len() {
        return;
    }
    let mut sorted: Vec<f32> = scores.to_vec();
    sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let kth = sorted[k - 1];
    for s in scores.iter_mut() {
        if *s < kth {
            *s = f32::NEG_INFINITY;
        }
    }
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let total: f32 = e.iter().sum();
    e.into_iter().map(|x| x / total).collect()
}

/// `TopPLogitsWarper`: drop the least likely tokens whose total probability is at most `1 - p`,
/// always keeping the most likely one.
fn top_p(scores: &mut [f32], p: f32) {
    if p >= 1.0 {
        return;
    }
    let probs = softmax(scores);
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let mut cum = 0.0f32;
    let last = order.len() - 1;
    for (rank, &i) in order.iter().enumerate() {
        cum += probs[i];
        if cum <= 1.0 - p && rank != last {
            scores[i] = f32::NEG_INFINITY;
        }
    }
}

/// The index of the largest score; the first one on a tie, like `torch.argmax`.
pub fn argmax(scores: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &s) in scores.iter().enumerate() {
        if s > scores[best] || (scores[best].is_nan() && !s.is_nan()) {
            best = i;
        }
    }
    best as u32
}

pub struct Sampler {
    cfg: GenerationConfig,
    prompt_len: usize,
    rng: StdRng,
}

impl Sampler {
    pub fn new(cfg: GenerationConfig, prompt_len: usize, seed: u64) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            prompt_len,
            rng: StdRng::seed_from_u64(seed),
        })
    }

    /// Run the processors on `scores` (in place) without picking: what `output_scores` returns.
    /// `context` is the prompt followed by the tokens generated so far.
    pub fn process(&self, scores: &mut [f32], context: &[u32]) {
        let c = &self.cfg;
        let cur_len = context.len();
        apply_repetition_penalty(scores, context, c.repetition_penalty);
        no_repeat_ngram(scores, context, c.no_repeat_ngram_size);
        if !c.eos_token_ids.is_empty() {
            let too_short = cur_len < c.min_length
                || cur_len.saturating_sub(self.prompt_len) < c.min_new_tokens;
            if too_short {
                suppress(scores, &c.eos_token_ids);
            }
        }
        suppress(scores, &c.suppress_tokens);
        if cur_len == self.prompt_len {
            suppress(scores, &c.begin_suppress_tokens);
        }
        if c.do_sample {
            if c.temperature != 1.0 {
                scores.iter_mut().for_each(|s| *s /= c.temperature);
            }
            top_k(scores, c.top_k);
            top_p(scores, c.top_p);
        }
    }

    pub fn sample(&mut self, scores: &mut [f32], context: &[u32]) -> u32 {
        self.process(scores, context);
        if !self.cfg.do_sample {
            return argmax(scores);
        }
        let probs = softmax(scores);
        let mut r: f32 = self.rng.random();
        for (i, &p) in probs.iter().enumerate() {
            if r < p {
                return i as u32;
            }
            r -= p;
        }
        argmax(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn greedy_takes_first_max() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    }

    #[test]
    fn repetition_penalty_divides_positive_and_multiplies_negative() {
        let mut s = [2.0, -2.0, 2.0];
        apply_repetition_penalty(&mut s, &[0, 1, 1], 2.0);
        assert_eq!(s, [1.0, -4.0, 2.0]);
    }

    #[test]
    fn top_k_keeps_ties_and_top_p_keeps_the_head() {
        let mut s = [3.0, 1.0, 3.0, 0.0];
        top_k(&mut s, 1);
        assert_eq!(s, [3.0, f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY]);
        let mut s = [10.0, 0.0, 0.0];
        top_p(&mut s, 0.5);
        assert_eq!(s, [10.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
    }

    #[test]
    fn no_repeat_ngram_bans_the_completion() {
        let mut s = [0.0; 5];
        // context 1 2 3 1 2: the bigram prefix (2) was followed by 3 -> ban 3 for n=2.
        no_repeat_ngram(&mut s, &[1, 2, 3, 1, 2], 2);
        assert_eq!(s, [0.0, 0.0, 0.0, f32::NEG_INFINITY, 0.0]);
    }

    #[test]
    fn min_new_tokens_holds_back_eos() {
        let cfg = GenerationConfig {
            min_new_tokens: 2,
            eos_token_ids: vec![1],
            ..Default::default()
        };
        let mut s = Sampler::new(cfg, 3, 0).unwrap();
        assert_eq!(s.sample(&mut [0.0, 9.0, 1.0], &[5, 5, 5]), 2);
        assert_eq!(s.sample(&mut [0.0, 9.0, 1.0], &[5, 5, 5, 2, 2]), 1);
    }

    #[test]
    fn config_reads_defaults_and_refuses_unknown_processors() {
        let c = GenerationConfig::from_value(&json!({"eos_token_id": [1, 2], "max_new_tokens": 7}))
            .unwrap();
        assert_eq!(c.eos_token_ids, [1, 2]);
        assert_eq!(c.new_tokens(100), 7);
        assert_eq!(GenerationConfig::default().new_tokens(25), 1);
        assert_eq!(GenerationConfig::default().new_tokens(5), 15);
        assert!(GenerationConfig::from_value(&json!({"typical_p": 0.9})).is_err());
        assert!(GenerationConfig::from_value(&json!({"typical_p": 1.0, "num_beams": 1})).is_ok());
    }

    #[test]
    fn sampling_validates_like_transformers() {
        let cfg = GenerationConfig {
            do_sample: true,
            temperature: 0.0,
            ..Default::default()
        };
        let e = Sampler::new(cfg, 1, 0).err().unwrap().to_string();
        assert!(e.contains("set `do_sample=False`"), "{e}");
        let cfg = GenerationConfig {
            do_sample: true,
            top_k: 2,
            ..Default::default()
        };
        let mut s = Sampler::new(cfg, 0, 7).unwrap();
        for _ in 0..100 {
            assert!(s.sample(&mut [5.0, 4.0, -9.0, -9.0], &[]) < 2);
        }
    }
}
