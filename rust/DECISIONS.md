# Decisions

## ADR-001: Port the layer-streaming engine, not a line-by-line translation
Status: accepted (2026-12-12)
Context: AirLLM's Python mostly drives PyTorch and transformers, which do the math. Translating the
Python alone would keep PyTorch and gain no speed; `rust-anything analyze` marks the `airllm/` unit
blocked (runtime code generation) and finds no Rust crate for torch, transformers, safetensors or mlx.
Decision: Aeroxide reimplements the streaming engine in Rust on candle with its own CPU kernels:
split once into per-module files, then load, run and drop one module at a time with prefetch.
Consequences: each architecture's decoder is written in Rust; transformers is no longer a
dependency, and new architectures need Rust code.

## ADR-002: Scope is streamed inference for the Llama family first
Status: accepted (2026-12-12)
Decision: Llama, Mistral, Qwen2/2.5, Qwen3 (dense). Out of scope for now: training and LoRA, MLX,
RLHF and `anima` research code, MoE (Mixtral, DeepSeek, Kimi K3, Qwen3.8-Flash-Next), ChatGLM,
Baichuan, InternLM, 4/8-bit bitsandbytes compression, `delete_original`, n-gram cpu-resident tables.
Unsupported inputs fail with a clear error rather than run wrongly.

## ADR-003: Equivalence bar
Status: accepted (2026-12-12)
Decision: pure helpers pass `rust-anything gate` against recordings of the original. The model is
held to AirLLM end to end: identical greedy tokens and next-token scores (after the generation
config's processors) within 1e-4 absolute, CPU, float32, on small real models (`bench/parity.py`).

## ADR-004: Speed and memory goal
Status: accepted (2026-12-12)
Decision: faster tokens per second and lower peak memory than AirLLM on the same CPU and model,
published in the README with the machine named. The CUDA build is offered but untested: no CUDA
device was available.

## ADR-005: Public repository
Status: accepted (2026-12-12)
Decision: new public repository LijKott/Aeroxide, Apache-2.0, NOTICE crediting AirLLM, with an
unmodified copy of AirLLM's Python package in `airllm/` as the reference. Not a GitHub fork.

## ADR-006: Read safetensors only
Status: accepted (2026-12-12)
Context: AirLLM also reads PyTorch pickle checkpoints (`pytorch_model.bin`) through `torch.load`,
and prefers them when both formats exist. Reading pickles needs a Python unpickler.
Decision: Aeroxide reads safetensors only. With both present it uses the safetensors files; with
only `.bin` files it fails and prints a one-line conversion command. Intended difference.

## ADR-007: Compute in float32 on the CPU; weights stay in their file dtype
Status: accepted (2026-12-12)
Context: AirLLM defaults to the checkpoint dtype (bf16), which CPUs run slowly and which would make
the parity bar depend on bf16 rounding.
Decision: on the CPU, activations are float32 and weight matrices are widened from bf16/f16 as they
are read (exact). Parity is measured against AirLLM with `dtype=torch.float32`.

## ADR-008: Readahead, not populate, for prefetch
Status: accepted (2026-12-12)
Context: mapping each layer with MAP_POPULATE on the loader thread cost ~68 ms a token on
Qwen2.5-0.5B (page-table setup competing with the compute threads); `madvise(WILLNEED)` starts the
disk read without mapping pages.
Decision: the loader maps and advises WILLNEED; pages fault in during compute. 4.35 s -> 3.37 s for
30 tokens.

## ADR-009: Generation follows transformers' `generate`
Status: accepted (2026-12-12)
Context: AirLLM generates through transformers, which applies `generation_config.json`
(e.g. Qwen2.5-Instruct's repetition_penalty 1.1) even when greedy. Without it, Aeroxide picked
different tokens than AirLLM.
Decision: Aeroxide reads the same config and applies the same processors in the same order. The
CLI defaults to greedy (`do_sample=False`), as AirLLM's examples do; `--sample` uses the config.
