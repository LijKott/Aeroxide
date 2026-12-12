//! Aeroxide runs large language models on small memory by streaming them one layer at a time.
//!
//! It is a Rust port of [AirLLM](https://github.com/lyogavin/airllm): the checkpoint is split into
//! one file per module once, then every forward pass loads a module, runs it and drops it, with the
//! next module loading on a second thread.
//!
//! ```no_run
//! use aeroxide::{Aeroxide, GenerateOptions, Options};
//! let mut model = Aeroxide::from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", Options::default())?;
//! let ids = model.encode("The capital of France is")?;
//! let opts = GenerateOptions { max_new_tokens: Some(20), ..Default::default() };
//! let out = model.generate(&ids, &opts, |_| {})?;
//! println!("{}", model.decode(&out)?);
//! # Ok::<(), aeroxide::Error>(())
//! ```

pub mod config;
pub mod engine;
pub mod error;
pub mod kernels;
pub mod model;
pub mod plan;
pub mod quant;
pub mod sample;
pub mod split;
pub mod train;

pub use engine::{Aeroxide, GenerateOptions, Options, Profile};
pub use error::{Error, Result};
