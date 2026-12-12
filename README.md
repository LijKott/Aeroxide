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
| Architectures | Llama 2 / 3.x, Mistral, Qwen2 / Qwen2.5, Qwen3 (dense); RoPE default, linear and llama3 scaling; sliding windows |
| Checkpoints | safetensors, single file or sharded with `model.safetensors.index.json` |
| Devices | CPU (tested). CUDA builds with `--features cuda` but is **untested** |
| Generation | greedy and sampling with the model's `generation_config.json`: repetition penalty, no-repeat n-grams, min length, suppressed tokens, temperature, top-k, top-p. Settings Aeroxide does not implement are refused, not ignored |
| Not yet | MoE models (Mixtral, DeepSeek, Kimi), ChatGLM / Baichuan / InternLM, yarn / dynamic RoPE, beam search, 4/8-bit compression, PyTorch `.bin` checkpoints, LoRA training, Apple MLX, chat templates |

## Results

Same tokens as AirLLM, and next-token scores within 1e-4 of AirLLM's, on every model and prompt
below. Measured on an Intel i5-4670 (4 cores, 2013), CPU only, float32 compute, greedy decoding,
20 new tokens, fastest of 2 runs, warm page cache. Reproduce with `bench/parity.py`.

| Model | Prompt tokens | Max score diff | AirLLM | Aeroxide | Speed-up | AirLLM peak RSS | Aeroxide peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen2.5-0.5B-Instruct | 5 | 3.2e-05 | 7.46 s | 1.86 s | **4.0x** | 1247 MiB | 332 MiB |
| Qwen/Qwen2.5-0.5B-Instruct | 4 | 4.8e-05 | 7.90 s | 1.83 s | **4.3x** | 1247 MiB | 332 MiB |
| Qwen/Qwen2.5-0.5B-Instruct | 223 | 5.6e-05 | 8.69 s | 3.29 s | **2.6x** | 1247 MiB | 342 MiB |
| Qwen/Qwen3-0.6B | 5 | 2.6e-05 | 10.18 s | 2.42 s | **4.2x** | 1366 MiB | 397 MiB |
| Qwen/Qwen3-0.6B | 4 | 1.7e-05 | 10.27 s | 2.50 s | **4.1x** | 1366 MiB | 397 MiB |
| Qwen/Qwen3-0.6B | 223 | 2.2e-05 | 10.16 s | 4.87 s | **2.1x** | 1367 MiB | 500 MiB |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 6 | 1.1e-05 | 19.61 s | 3.90 s | **5.0x** | 828 MiB | 153 MiB |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 8 | 1.4e-05 | 19.64 s | 4.61 s | **4.3x** | 862 MiB | 172 MiB |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 248 | 9.1e-06 | 20.72 s | 7.30 s | **2.8x** | 878 MiB | 238 MiB |
| unsloth/Llama-3.2-1B-Instruct | 6 | 1.5e-05 | 19.05 s | 4.10 s | **4.6x** | 2001 MiB | 673 MiB |
| unsloth/Llama-3.2-1B-Instruct | 5 | 1.6e-05 | 17.69 s | 4.10 s | **4.3x** | 2002 MiB | 672 MiB |
| unsloth/Llama-3.2-1B-Instruct | 224 | 1.3e-05 | 18.89 s | 7.07 s | **2.7x** | 2002 MiB | 677 MiB |

The same check passes on small random-weight models that reach paths these models do not
(`bench/make_tiny.py`): Mistral with a 16-token sliding window and GELU, Qwen2 with windows on
upper layers, Llama with linear RoPE and attention/MLP biases, llama3 RoPE with a tied head, and
sharded checkpoints.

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
| `-n N` | new tokens (default: the model's generation config, else 20 tokens counting the prompt, like transformers) |
| `--json` | print tokens, text and timings as JSON |

As a library:

```rust
use aeroxide::{Aeroxide, GenerateOptions, Options};

let mut model = Aeroxide::from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", Options::default())?;
let ids = model.encode("The capital of France is")?;
let out = model.generate(&ids, &GenerateOptions { max_new_tokens: Some(20), ..Default::default() }, |_| {})?;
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
checkpoint planning helpers (`layer_owner`, `cpu_resident_module_names`) were ported first and
passed `rust-anything gate` against 202 recorded calls of the original; `cargo test` replays that
recording (`crates/aeroxide/tests/data/split_plan_cases.jsonl`) on the versions in `plan.rs`. The tensor code has no Python-callable equivalent to record, so it is
held to AirLLM end to end by `bench/parity.py`: identical generated tokens and next-token scores
within 1e-4. Decisions and their reasons are in [rust/DECISIONS.md](rust/DECISIONS.md).

To rerun the comparison, install AirLLM (`pip install airllm`, or an editable clone) with PyTorch
and transformers in a Python environment and run `bench/parity.py` from it.

## License

Apache License 2.0, like AirLLM. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
Aeroxide is an independent port and is not affiliated with the AirLLM authors.
