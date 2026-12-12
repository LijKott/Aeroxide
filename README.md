# Aeroxide

Run large language models on small memory, one layer at a time. Aeroxide is a Rust port of
[AirLLM](https://github.com/lyogavin/airllm): it splits a Hugging Face checkpoint into one file
per layer once, then runs every forward pass by loading a layer, running it and dropping it,
with the next layer's read already under way on a second thread. Peak memory is roughly one
layer plus the key/value cache instead of the whole model.

It is a single static binary and a Rust library with no Python, PyTorch or transformers at
runtime, and it produces the same tokens as AirLLM.

## Status

| | |
| --- | --- |
| Architectures | Llama 2 / 3.x (incl. llama3 RoPE scaling), Mistral, Qwen2 / Qwen2.5, Qwen3 (dense) |
| Checkpoints | safetensors, single file or sharded with `model.safetensors.index.json` |
| Devices | CPU (tested). CUDA builds with `--features cuda` but is **untested** |
| Generation | greedy and sampling, with the model's `generation_config.json` (repetition penalty, temperature, top-k, top-p) |
| Not yet | MoE models (Mixtral, DeepSeek, Kimi), ChatGLM / Baichuan / InternLM, 4/8-bit compression, PyTorch `.bin` checkpoints, LoRA training, Apple MLX, chat templates |

## Results

Same tokens as AirLLM, and next-token scores within 1e-4 of AirLLM's, on every model and prompt
below. Measured on an Intel i5-4670 (4 cores, 2013), CPU only, float32 compute, greedy decoding,
20 new tokens, warm page cache. Reproduce with `bench/parity.py`.

| Model | Prompt tokens | Max score diff | AirLLM | Aeroxide | Speed-up | AirLLM peak RSS | Aeroxide peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
RESULTS_TABLE

Peak RSS counts the whole process, including Python, PyTorch and transformers for AirLLM.
Small models are used because they fit this machine; the layer-streaming design is the same for
70B models, where the disk read of each layer dominates. Aeroxide also reads the next layer from
disk while the current one computes.

## Install

```sh
cargo install --git https://github.com/LijKott/Aeroxide aeroxide
# GPU (untested): cargo install --git https://github.com/LijKott/Aeroxide aeroxide --features cuda
```

## Use

```sh
# Downloads from Hugging Face on first use (set HF_TOKEN for gated models), splits, then runs.
aeroxide generate Qwen/Qwen2.5-0.5B-Instruct -p "The capital of France is" -n 40 --stats

# A local checkpoint directory works too; split once ahead of time if you like.
aeroxide split /models/Llama-3.1-8B --split-dir /fast-disk/llama
aeroxide generate /models/Llama-3.1-8B --split-dir /fast-disk/llama -p "Once upon a time" --sample
```

| Option | Meaning |
| --- | --- |
| `--split-dir DIR` | where the per-layer files go (default: inside the checkpoint) |
| `--sample` | sample with the model's temperature / top-k / top-p (default: greedy) |
| `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, `--seed` | override the model's generation config |
| `--resident-mib N` | keep up to N MiB of layers mapped between tokens: much faster when RAM allows |
| `--no-prefetch` | load each layer only when it runs |
| `--max-seq-len N` | prompt plus output limit (default 512, like AirLLM) |
| `--json` | print tokens, text and timings as JSON |

As a library:

```rust
use aeroxide::{Aeroxide, GenerateOptions, Options};

let mut model = Aeroxide::from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", Options::default())?;
let ids = model.encode("The capital of France is")?;
let out = model.generate(&ids, &GenerateOptions { max_new_tokens: 20, ..Default::default() }, |_| {})?;
println!("{}", model.decode(&out)?);
```

The split directory has AirLLM's layout (`model.layers.0.safetensors` plus a `.done` marker per
module), so a model split by either tool loads in the other.

## How it is faster

- **No conversion pass.** Weight matrices stay in the memory-mapped layer file; the matrix-vector
  kernel widens bf16 to f32 in registers as it reads (exact, a 16-bit shift). AirLLM copies each
  layer into tensors, then into the device.
- **Only the embedding rows a token needs** are read, not the whole table.
- **Readahead instead of copies**: the loader thread asks the kernel to read the next layer while
  the current one computes, without touching its pages.
- **Prompt in one GEMM** per matrix; only the last position's logits are computed while generating.
- **Splitting copies bytes**: tensors are copied straight from the mapped shards, and a shard that
  holds exactly one layer is hard-linked instead of copied.

## How it was ported and checked

The port was done with [rust-anything](https://github.com/erkamyaman/rust-anything). AirLLM's
checkpoint planning helpers (`layer_owner`, `cpu_resident_module_names`) are ported in
`rust/split-plan-rs` and checked against 202 recorded calls of the original
(`rust-anything gate` passes); the typed versions in `crates/aeroxide/src/plan.rs` replay the same
recording in `cargo test`. The tensor code has no Python-callable equivalent to record, so it is
held to AirLLM end to end by `bench/parity.py`: identical generated tokens and next-token scores
within 1e-4. Decisions and their reasons are in [rust/DECISIONS.md](rust/DECISIONS.md).

`airllm/` is an unmodified copy of AirLLM's Python package, kept as the reference the port is
checked against.

## License

Apache License 2.0, like AirLLM. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
Aeroxide is an independent port and is not affiliated with the AirLLM authors.
