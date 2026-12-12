//! Picking the next token, as transformers' `generate` does.
//!
//! The logits go through the same processors, in the same order: repetition penalty, then (when
//! sampling) temperature, top-k and top-p, then the pick. Their defaults come from the model's
//! `generation_config.json`, which is what AirLLM gets from transformers.

use std::path::Path;

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::Value;

/// The sampling fields of `generation_config.json`, with transformers' defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationConfig {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            do_sample: false,
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.0,
        }
    }
}

impl GenerationConfig {
    pub fn from_dir(model_path: &Path) -> Self {
        let Ok(text) = std::fs::read(model_path.join("generation_config.json")) else {
            return Self::default();
        };
        let Ok(v) = serde_json::from_slice::<Value>(&text) else {
            return Self::default();
        };
        let d = Self::default();
        let f = |k: &str, def: f32| v.get(k).and_then(Value::as_f64).map_or(def, |x| x as f32);
        Self {
            do_sample: v.get("do_sample").and_then(Value::as_bool).unwrap_or(d.do_sample),
            temperature: f("temperature", d.temperature),
            top_k: v
                .get("top_k")
                .and_then(Value::as_u64)
                .map_or(d.top_k, |k| k as usize),
            top_p: f("top_p", d.top_p),
            repetition_penalty: f("repetition_penalty", d.repetition_penalty),
        }
    }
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
    rng: StdRng,
}

impl Sampler {
    pub fn new(cfg: GenerationConfig, seed: u64) -> Self {
        Self {
            cfg,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Run the processors on `scores` (in place) without picking: what `output_scores` returns.
    pub fn process(&self, scores: &mut [f32], context: &[u32]) {
        apply_repetition_penalty(scores, context, self.cfg.repetition_penalty);
        if self.cfg.do_sample {
            if self.cfg.temperature != 1.0 {
                scores.iter_mut().for_each(|s| *s /= self.cfg.temperature);
            }
            top_k(scores, self.cfg.top_k);
            top_p(scores, self.cfg.top_p);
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
    fn sampling_stays_inside_the_kept_set() {
        let cfg = GenerationConfig {
            do_sample: true,
            top_k: 2,
            ..GenerationConfig::default()
        };
        let mut s = Sampler::new(cfg, 7);
        for _ in 0..100 {
            let mut scores = [5.0, 4.0, -9.0, -9.0];
            assert!(s.sample(&mut scores, &[]) < 2);
        }
    }
}
