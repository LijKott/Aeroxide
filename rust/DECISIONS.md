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

## ADR-010: Fail on what is not implemented, never run it differently
Status: accepted (2026-12-12)
Context: an independent review of the port found settings Aeroxide read loosely: RoPE scaling types
other than llama3, `hidden_act`, per-model sliding-window rules, bias flags, missing or extra layer
tensors, and generation processors transformers turns on from `generation_config.json`.
Decision: each is now either implemented as transformers does it (linear and llama3 RoPE; silu,
gelu, tanh-gelu, relu; Mistral/Qwen2/Qwen3 window rules; attention, qkv and MLP biases; repetition
penalty, no-repeat n-grams, min length, min new tokens, suppressed tokens, max length) or refused
with an error naming it (yarn/dynamic/longrope RoPE, beam search, typical-p, bad words, forced
tokens, ...). A layer file must hold exactly the tensors its architecture uses.
Consequences: some checkpoints that AirLLM runs are refused until their feature is ported.

## ADR-011: Follow AirLLM where it was loose, not only where it was strict
Status: accepted (2026-12-12)
Decision: no `max_seq_len` limit (AirLLM stores it and never reads it); the end-of-sequence token
comes from `generation_config.json` only (AirLLM uses a blank config when the file is missing,
so generation then runs to its length limit); the output head is the embedding exactly when the
config ties them.

## ADR-012: Split behavior where AirLLM's splitter is broken
Status: accepted by the user (2026-12-12): "whichever way is faster and more efficient"
Context: the review found two inputs where AirLLM writes incomplete layer files: shards numbered
from 0 (`model-00000-of-...`; its shard cursor starts at 0 and never loads shard 0) and a module
spread over several files without `-` in their names (only the first is loaded). It also uses the
`.bin` index when both formats exist, and raises on a broken symlink in `check_space`.
Decision: Aeroxide writes every module complete in these cases instead of reproducing the
incomplete files, which would only fail later or produce wrong output. Intended differences.

## ADR-013: The repository holds no AirLLM code
Status: accepted (2026-12-12), supersedes the reference copy of ADR-005
Decision: the copies of AirLLM's Python package and tests, and the rust-anything PyO3 scaffold of
the helper unit, are removed. The helper recording moves to `crates/aeroxide/tests/data`; the
parity scripts run against an AirLLM installed outside the repository.

## ADR-014: Mixture-of-experts models are checked against transformers
Status: accepted (2026-12-12)
Context: AirLLM (upstream 7101144) cannot load Mixtral, Qwen2/3-MoE or DeepSeek V2/V3 with
transformers 5: its splitter keeps the per-expert checkpoint names (`block_sparse_moe.experts.0.w1`)
while transformers 5 builds fused expert parameters, and AirLLM has no conversion
(`AttributeError: 'MixtralDecoderLayer' object has no attribute 'block_sparse_moe'`).
Decision: for these architectures `bench/parity.py --reference transformers` compares against
transformers itself, the code AirLLM wraps, with the same bar (same tokens, scores within 1e-4).

## ADR-015: Fine-grained FP8 uses fixed blocks
Status: accepted (2026-12-12)
Context: DeepSeek-V3/R1 and Kimi K2 ship e4m3 weights with float32 `weight_scale_inv` per
128 x 128 block; some matrices (DeepSeek-V3's 576-row `kv_a_proj_with_mqa`) end in a partial
block. transformers' CPU loader derives the block from the scale grid, which is wrong (or raises)
for partial blocks; its GPU path and DeepSeek's reference use the fixed block size.
Decision: Aeroxide reads FP8 weights in place and multiplies by the fixed-block scale in float32,
exactly like transformers' dequantization where it is right. Other quantization methods are refused.

## ADR-016: Kimi K3 is deferred
Status: accepted (2026-12-12)
Context: Kimi K3 (`kimi_k3` / `kimi_linear`) is a new architecture: delta-rule linear attention
layers, gated MLA, latent MoE, a `situ` activation, attention residuals and MXFP4 experts, in about
2,600 lines of remote code that requires CUDA and flash-attn even to run.
Decision: Aeroxide refuses it with a message saying so, rather than ship a port nothing here can
check. Kimi K2 (the DeepSeek-V3 architecture) is supported.

## ADR-017: Families with their own model code are checked through the built-in they equal
Status: accepted (2026-12-12)
Context: ChatGLM 2/3 (and the original GLM-4-9B), InternLM 1/2 and Baichuan 1/2 ship their own
modeling code (`trust_remote_code`). Running that downloaded code was not allowed here.
Decision: Aeroxide maps each family's names and fused layouts onto the architecture transformers
has built in (ChatGLM -> `glm`, InternLM -> Llama with biases and dynamic NTK, InternLM2 -> Llama
with a grouped `wqkv`, Baichuan -> Llama with `W_pack`, Baichuan 2's normalized head), following
their published modeling files read as text. `bench/make_families.py` writes each family's layout
next to the built-in model with the same weights; parity runs AirLLM on the built-in one.
Baichuan 13B (ALiBi) has no built-in equal: it is checked against `bench/ref_alibi.py`, a short
re-implementation of its published attention, which is weaker evidence. Variants of Baichuan are
told apart by reading `modeling_baichuan.py` as text (`_gen_alibi_mask`, `class NormHead`).
Consequences: nothing here ran the labs' own code; if it differs from what it publishes, these
checks would not see it.

## ADR-018: AirLLM's 4/8-bit compression, byte for byte
Status: accepted (2026-12-12)
Context: AirLLM compresses with bitsandbytes on CUDA only (`v.cuda()`), so it cannot run here.
Decision: `split --compression 4bit|8bit` writes AirLLM's file layout (`splitted_model.4bit`, codes
plus `.4bit.absmax/.quant_map/.quant_state.bitsandbytes__nf4` or `.8bit.absmax/.code`) with the
values bitsandbytes 0.51 computes on the CPU: NF4 as its reference kernel does; 8-bit through its CPU
lookup table (`build_quantize_lut` / `norm_to_lut_index` in csrc/cpu_ops.cpp), which is not always
the nearest code. The kernels decode the codes in place, `code[q] * absmax` rounded to the original
dtype (NF4) or float16 (8-bit), as AirLLM's `uncompress_layer_state_dict` does.
`bench/check_compression.py` requires every written tensor to equal bitsandbytes' (0 of 797 differ
for Qwen2.5-0.5B 4-bit, 0 of 628 for 8-bit) and builds the dequantized reference for parity.
Consequences: bitsandbytes' CUDA kernels may pick other codes than its CPU ones at bucket edges; a
split written by AirLLM on a GPU still loads, with the codes it holds.

## ADR-019: Streamed LoRA training, checked against AirLLM's own LoRA pieces
Status: accepted (2026-12-12)
Context: AirLLM's `AirLLMLoRA` trains only Qwen3.5 / Qwen3.8, architectures Aeroxide does not run.
Its method is general: frozen layers streamed from disk, each layer's input kept, the layer recomputed
with gradients on the way back, LoRA `y = x W^T + (x A^T) B^T * alpha / r` on the target linears,
`chunked_linear_cross_entropy` on the shifted hidden states, AdamW.
Decision: `aeroxide train` does the same for the dense architectures Aeroxide runs (MoE and MLA
refused), with AirLLM's data formats (`load_records`, `encode_record`) and its adapter names
(`model.layers.N.self_attn.q_proj.lora_A`), saved as safetensors instead of a torch pickle.
`generate --adapter` applies one. `bench/ref_lora.py` trains the same transformers model with
AirLLM's `inject_lora` and `chunked_linear_cross_entropy` and `torch.optim.AdamW`.
Bar: per-step losses within 1e-4 and the whole adapter update within 2% (relative L2). Adam divides
by the gradient's size, so elements whose gradient is noise-level take full steps of either sign; on
Qwen2.5-0.5B 574 of 2.2M elements differ by more than 1e-4, the update by 0.94% overall.

## ADR-020: The Mac path is Metal and Accelerate, tested on Apple silicon in CI
Status: accepted (2026-12-12)
Context: AirLLM runs Llama-family models on macOS through MLX (`airllm_llama_mlx.py`,
`MlxModelPersister`). Aeroxide's CPU path already runs on macOS; there is no Mac here.
Decision: `--features metal` with `--metal` runs on the Apple GPU through candle, and
`--features accelerate` uses Apple's BLAS. CI runs every test, including `tests/smoke.rs` (split,
generate, 4/8-bit, LoRA training, adapters on a tiny model), on `macos-latest` (Apple silicon), and
builds the Metal feature there. Metal itself is built, not run: CI has no Metal device, so like CUDA
it stays untested until someone runs it on a Mac. The Intel MKL feature was dropped: its dependency
pins `once_cell` 1.19, which the Metal kernels cannot use in the same lockfile.
