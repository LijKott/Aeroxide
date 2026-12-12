use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use aeroxide::{Aeroxide, GenerateOptions, Options};
use clap::{Parser, Subcommand};

/// Run large language models on small memory, one layer at a time.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Args, Clone)]
struct ModelArgs {
    /// A local checkpoint directory or a Hugging Face repo id (owner/name).
    model: String,
    /// Where to write the per-layer split (default: inside the checkpoint directory).
    #[arg(long)]
    split_dir: Option<PathBuf>,
    /// Load each layer only when it runs, without overlapping the next load.
    #[arg(long)]
    no_prefetch: bool,
    /// Keep up to this many MiB of decoded layers in memory between tokens.
    #[arg(long, default_value_t = 0)]
    resident_mib: usize,
    /// Use AirLLM's compressed layers: `4bit` (NF4, about 0.28x the disk and reads) or `8bit`.
    #[arg(long)]
    compression: Option<String>,
    /// A LoRA adapter (safetensors, as `train --save-adapter` writes it) to apply.
    #[arg(long)]
    adapter: Option<PathBuf>,
    /// The adapter's alpha (its scale is alpha / rank).
    #[arg(long, default_value_t = 32.0)]
    lora_alpha: f64,
    /// Run on the first CUDA GPU (needs a build with `--features cuda`).
    #[arg(long)]
    cuda: bool,
    /// Run on the Apple GPU (needs a build with `--features metal`).
    #[arg(long, conflicts_with = "cuda")]
    metal: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Split a checkpoint into one file per layer.
    Split {
        model: String,
        #[arg(long)]
        split_dir: Option<PathBuf>,
        /// Compress the layers like AirLLM: `4bit` (NF4) or `8bit`.
        #[arg(long)]
        compression: Option<String>,
    },
    /// Generate text after a prompt.
    Generate {
        #[command(flatten)]
        model: ModelArgs,
        /// The prompt, used as is (no chat template).
        #[arg(
            short,
            long,
            required_unless_present = "prompt_ids",
            default_value = ""
        )]
        prompt: String,
        /// The prompt as comma-separated token ids, for checkpoints without a tokenizer.json.
        #[arg(long, value_delimiter = ',')]
        prompt_ids: Option<Vec<u32>>,
        /// Default: the model's generation config (max_length 20 counting the prompt when it
        /// sets neither).
        #[arg(short = 'n', long)]
        max_new_tokens: Option<usize>,
        /// Sample with the model's temperature, top-k and top-p instead of picking the most
        /// likely token.
        #[arg(long)]
        sample: bool,
        #[arg(long)]
        temperature: Option<f32>,
        #[arg(long)]
        top_k: Option<usize>,
        #[arg(long)]
        top_p: Option<f32>,
        /// Default: the model's generation_config.json (1.0 when it has none).
        #[arg(long)]
        repetition_penalty: Option<f32>,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Print where the time went.
        #[arg(long)]
        stats: bool,
        /// Print one JSON object (tokens, text, timings) instead of streaming text.
        #[arg(long)]
        json: bool,
    },
    /// Train a LoRA adapter with the frozen model streamed from disk (AirLLM's AirLLMLoRA).
    Train {
        #[command(flatten)]
        model: ModelArgs,
        /// Examples: .jsonl / .json (`text`, `prompt`+`completion`, `instruction`+`output`,
        /// `messages`) or .txt (blank-line-separated).
        #[arg(long)]
        data: PathBuf,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 1)]
        epochs: usize,
        /// Stop after this many steps (one example per step).
        #[arg(long)]
        steps: Option<usize>,
        #[arg(long, default_value_t = 1e-4)]
        lr: f64,
        #[arg(long, default_value_t = 0.0)]
        weight_decay: f64,
        #[arg(long, default_value_t = 16)]
        lora_r: usize,
        /// Linears to adapt, by their last name component.
        #[arg(long, value_delimiter = ',')]
        targets: Option<Vec<String>>,
        /// Start from this adapter instead of a fresh one.
        #[arg(long)]
        init_adapter: Option<PathBuf>,
        #[arg(long)]
        save_adapter: Option<PathBuf>,
        /// Tokens per chunk of the loss.
        #[arg(long, default_value_t = 64)]
        ce_chunk: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Print each step as a JSON line.
        #[arg(long)]
        json: bool,
    },
    /// Print the logits of the last prompt token as JSON (for parity checks).
    Logits {
        #[command(flatten)]
        model: ModelArgs,
        /// The prompt, used as is (no chat template).
        #[arg(
            short,
            long,
            required_unless_present = "prompt_ids",
            default_value = ""
        )]
        prompt: String,
        /// The prompt as comma-separated token ids, for checkpoints without a tokenizer.json.
        #[arg(long, value_delimiter = ',')]
        prompt_ids: Option<Vec<u32>>,
    },
}

fn parse_compression(s: &str) -> aeroxide::Result<aeroxide::quant::Compression> {
    aeroxide::quant::Compression::parse(s).ok_or_else(|| {
        aeroxide::Error::Value(format!("compression must be 4bit or 8bit, not {s:?}"))
    })
}

fn options(a: &ModelArgs) -> aeroxide::Result<Options> {
    let device = if a.cuda {
        candle_core::Device::new_cuda(0)?
    } else if a.metal {
        candle_core::Device::new_metal(0)?
    } else {
        candle_core::Device::Cpu
    };
    Ok(Options {
        layer_shards_saving_path: a.split_dir.clone(),
        prefetching: !a.no_prefetch,
        device,
        resident_bytes: a.resident_mib * 1024 * 1024,
        compression: a
            .compression
            .as_deref()
            .map(parse_compression)
            .transpose()?,
        ..Options::default()
    })
}

fn peak_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

fn open(a: &ModelArgs) -> aeroxide::Result<Aeroxide> {
    let mut m = Aeroxide::from_pretrained(&a.model, options(a)?)?;
    if let Some(p) = &a.adapter {
        m.load_adapter(p, a.lora_alpha)?;
    }
    Ok(m)
}

fn run(cli: Cli) -> aeroxide::Result<()> {
    match cli.command {
        Command::Train {
            model,
            data,
            seq_len,
            epochs,
            steps,
            lr,
            weight_decay,
            lora_r,
            targets,
            init_adapter,
            save_adapter,
            ce_chunk,
            seed,
            json,
        } => {
            use aeroxide::train::{LoraOptions, Trainer, encode_record, load_records};
            let m = Aeroxide::from_pretrained(&model.model, options(&model)?)?;
            let records = load_records(&data)?;
            let examples = records
                .iter()
                .map(|(t, p)| encode_record(&m, t, p.as_deref(), seq_len))
                .collect::<aeroxide::Result<Vec<_>>>()?;
            let mut opts = LoraOptions {
                r: lora_r,
                alpha: model.lora_alpha,
                lr,
                weight_decay,
                seed,
                ce_chunk,
                ..LoraOptions::default()
            };
            if let Some(t) = targets {
                opts.targets = t;
            }
            let mut trainer = Trainer::new(m, opts)?;
            if let Some(p) = &init_adapter {
                trainer.load_adapter(p)?;
            }
            let mut step = 0usize;
            'outer: for epoch in 0..epochs {
                for ex in &examples {
                    if steps.is_some_and(|s| step >= s) {
                        break 'outer;
                    }
                    let t = Instant::now();
                    let loss = trainer.train_step(ex)?;
                    let secs = t.elapsed().as_secs_f64();
                    if json {
                        println!(
                            "{}",
                            serde_json::json!({"step": step, "epoch": epoch, "loss": loss, "tokens": ex.ids.len(), "seconds": secs})
                        );
                    } else {
                        println!(
                            "step {step} epoch {epoch} loss {loss:.4} ({} tokens, {secs:.2}s)",
                            ex.ids.len()
                        );
                    }
                    step += 1;
                }
            }
            if let Some(p) = &save_adapter {
                trainer.save_adapter(p)?;
                eprintln!("saved adapter to {}", p.display());
            }
            if json {
                eprintln!("peak RSS {:.0} MiB", peak_rss_mib().unwrap_or(f64::NAN));
            }
        }
        Command::Split {
            model,
            split_dir,
            compression,
        } => {
            let path = aeroxide::split::resolve_checkpoint(&model)?;
            let r = aeroxide::split::split_and_save_layers(
                &path,
                split_dir.as_deref(),
                &aeroxide::split::layer_names_for(&path),
                compression.as_deref().map(parse_compression).transpose()?,
            )?;
            if r.already_done {
                println!("saved layers already found in {}", r.saving_path.display());
            } else {
                println!(
                    "split {} modules into {} ({} written, {} linked)",
                    r.layers.len(),
                    r.saving_path.display(),
                    r.written,
                    r.linked
                );
            }
        }
        Command::Generate {
            model,
            prompt,
            prompt_ids,
            max_new_tokens,
            sample,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            seed,
            stats,
            json,
        } => {
            let mut m = open(&model)?;
            let ids = match &prompt_ids {
                Some(ids) => ids.clone(),
                None => m.encode(&prompt)?,
            };
            let opts = GenerateOptions {
                max_new_tokens,
                do_sample: Some(sample),
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                seed,
            };
            let t = Instant::now();
            let mut first: Option<f64> = None;
            let mut printed = String::new();
            let mut all = Vec::new();
            let mut stdout = std::io::stdout();
            let tokenizer = m.tokenizer.clone();
            let no_tokenizer = m.tokenizer.is_none();
            if !json && !no_tokenizer {
                print!("{prompt}");
            }
            let out = m.generate(&ids, &opts, |tok| {
                if json {
                    first.get_or_insert(t.elapsed().as_secs_f64());
                    return;
                }
                first.get_or_insert(t.elapsed().as_secs_f64());
                all.push(tok);
                // Print the text decoded so far minus what is already on screen.
                if let Some(tk) = tokenizer.as_ref().and_then(|t| t.decode(&all, true).ok())
                    && tk.len() > printed.len()
                    && tk.starts_with(&printed)
                    && !tk.ends_with('\u{FFFD}')
                {
                    print!("{}", &tk[printed.len()..]);
                    let _ = stdout.flush();
                    printed = tk;
                }
            });
            let out = out?;
            let text = if no_tokenizer {
                format!("{out:?}")
            } else {
                m.decode(&out)?
            };
            if json {
                let total = t.elapsed().as_secs_f64();
                let p = &m.profile;
                println!(
                    "{}",
                    serde_json::json!({
                        "ids": ids,
                        "new_tokens": out,
                        "text": text,
                        "generate_s": total,
                        "first_token_s": first.unwrap_or(0.0),
                        "tok_per_s": out.len() as f64 / total,
                        "load_s": p.load.as_secs_f64(),
                        "compute_s": p.compute.as_secs_f64(),
                        "peak_rss_mib": peak_rss_mib(),
                    })
                );
                return Ok(());
            }
            match text.strip_prefix(printed.as_str()) {
                Some(rest) => println!("{rest}"),
                None => println!(),
            }
            if stats {
                let total = t.elapsed().as_secs_f64();
                let p = &m.profile;
                eprintln!(
                    "{} prompt tokens, {} new tokens in {:.2}s ({:.2} tok/s after the first at {:.2}s)",
                    ids.len(),
                    out.len(),
                    total,
                    (out.len().saturating_sub(1)) as f64 / (total - first.unwrap_or(0.0)).max(1e-9),
                    first.unwrap_or(0.0)
                );
                eprintln!(
                    "load {:.2}s (waited {:.2}s), compute {:.2}s over {} passes; largest layer {:.1} MiB; peak RSS {:.0} MiB",
                    p.load.as_secs_f64(),
                    p.wait.as_secs_f64(),
                    p.compute.as_secs_f64(),
                    p.passes,
                    p.peak_module_bytes as f64 / 1048576.0,
                    peak_rss_mib().unwrap_or(f64::NAN)
                );
            }
        }
        Command::Logits {
            model,
            prompt,
            prompt_ids,
        } => {
            let mut m = open(&model)?;
            let ids = match &prompt_ids {
                Some(ids) => ids.clone(),
                None => m.encode(&prompt)?,
            };
            let logits = m.forward_last(&ids)?;
            let last: Vec<f32> = logits.get(0)?.to_vec1()?;
            let mut scores = last.clone();
            let g = m.generation_config(&GenerateOptions {
                do_sample: Some(false),
                ..GenerateOptions::default()
            });
            aeroxide::sample::Sampler::new(g, ids.len(), 0)?.process(&mut scores, &ids);
            println!(
                "{}",
                serde_json::json!({"ids": ids, "logits": last, "scores": scores})
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
