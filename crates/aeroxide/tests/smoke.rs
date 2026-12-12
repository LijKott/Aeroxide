//! End to end on a tiny random Llama written here: split, generate, compress, train, adapter.
//! Parity with AirLLM is checked by `bench/parity.py`; this runs the whole CPU path anywhere
//! `cargo test` runs (CI includes macOS on Apple silicon).

use std::path::Path;

use aeroxide::train::{Example, LoraOptions, Trainer};
use aeroxide::{Aeroxide, GenerateOptions, Options};
use safetensors::{Dtype, tensor::TensorView};

fn write_model(dir: &Path) {
    let (h, inter, layers, vocab) = (32usize, 64usize, 2usize, 50usize);
    let mut seed = 1u64;
    let mut rnd = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = ((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.4;
                half::bf16::from_f32(x).to_bits().to_le_bytes()
            })
            .collect()
    };
    let mut t: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![vocab, h],
            rnd(vocab * h),
        ),
        ("model.norm.weight".into(), vec![h], rnd(h)),
        ("lm_head.weight".into(), vec![vocab, h], rnd(vocab * h)),
    ];
    for i in 0..layers {
        let p = format!("model.layers.{i}.");
        for (n, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![h, h]),
            ("self_attn.k_proj.weight", vec![h / 2, h]),
            ("self_attn.v_proj.weight", vec![h / 2, h]),
            ("self_attn.o_proj.weight", vec![h, h]),
            ("mlp.gate_proj.weight", vec![inter, h]),
            ("mlp.up_proj.weight", vec![inter, h]),
            ("mlp.down_proj.weight", vec![h, inter]),
        ] {
            let n_el = shape.iter().product();
            t.push((format!("{p}{n}"), shape, rnd(n_el)));
        }
    }
    let views: Vec<(String, TensorView<'_>)> = t
        .iter()
        .map(|(n, s, b)| {
            (
                n.clone(),
                TensorView::new(Dtype::BF16, s.clone(), b).unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    let cfg = serde_json::json!({"model_type": "llama", "vocab_size": vocab, "hidden_size": h,
        "intermediate_size": inter, "num_hidden_layers": layers, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "torch_dtype": "bfloat16"});
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": 2, "repetition_penalty": 1.1}"#,
    )
    .unwrap();
}

fn generate(model: &mut Aeroxide) -> Vec<u32> {
    let opts = GenerateOptions {
        max_new_tokens: Some(6),
        ..GenerateOptions::default()
    };
    model.generate(&[1, 5, 9, 13], &opts, |_| {}).unwrap()
}

#[test]
fn split_generate_compress_and_train() {
    let dir = tempfile::tempdir().unwrap();
    write_model(dir.path());
    let path = dir.path().to_str().unwrap();

    let mut m = Aeroxide::from_pretrained(path, Options::default()).unwrap();
    let out = generate(&mut m);
    assert!(!out.is_empty() && out.len() <= 6);
    let logits: Vec<f32> = m
        .forward_last(&[1, 2, 3])
        .unwrap()
        .get(0)
        .unwrap()
        .to_vec1()
        .unwrap();
    assert!(logits.iter().all(|x| x.is_finite()));
    // Prefetching off gives the same tokens.
    let mut slow = Aeroxide::from_pretrained(
        path,
        Options {
            prefetching: false,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(generate(&mut slow), out);

    // Compressed splits run and stay close to the full model.
    for c in [
        aeroxide::quant::Compression::Bits8,
        aeroxide::quant::Compression::Bits4,
    ] {
        let mut q = Aeroxide::from_pretrained(
            path,
            Options {
                compression: Some(c),
                ..Options::default()
            },
        )
        .unwrap();
        let ql: Vec<f32> = q
            .forward_last(&[1, 2, 3])
            .unwrap()
            .get(0)
            .unwrap()
            .to_vec1()
            .unwrap();
        let worst = logits
            .iter()
            .zip(&ql)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 0.5, "{c:?}: logits moved by {worst}");
    }

    // A few LoRA steps lower the loss on a repeated example, and the adapter loads back.
    let mut trainer = Trainer::new(
        m,
        LoraOptions {
            r: 4,
            lr: 1e-2,
            ..LoraOptions::default()
        },
    )
    .unwrap();
    let ex = Example {
        ids: vec![1, 5, 9, 13, 17, 21],
        labels: vec![1, 5, 9, 13, 17, 21],
    };
    let first = trainer.train_step(&ex).unwrap();
    let mut last = first;
    for _ in 0..5 {
        last = trainer.train_step(&ex).unwrap();
    }
    assert!(last < first, "loss {first} -> {last}");
    let adapter = dir.path().join("adapter.safetensors");
    trainer.save_adapter(&adapter).unwrap();
    let mut tuned = Aeroxide::from_pretrained(path, Options::default()).unwrap();
    tuned.load_adapter(&adapter, 32.0).unwrap();
    let tl: Vec<f32> = tuned
        .forward_last(&[1, 2, 3])
        .unwrap()
        .get(0)
        .unwrap()
        .to_vec1()
        .unwrap();
    assert!(tl != logits);
}
