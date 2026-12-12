# Port map

Goal: AirLLM's layer-streaming inference as a Rust binary and library, faster and leaner than the
original, with the same output. Decisions: [DECISIONS.md](DECISIONS.md) (ADR-001 to ADR-020).
Terms: [GLOSSARY.md](GLOSSARY.md). 

| Unit | State | Proof |
| --- | --- | --- |
| `airllm/utils.py`: `layer_owner`, `cpu_resident_module_names` | done | rust-anything gate passed (202/202); recording replayed by `cargo test` |
| `airllm/utils.py`: split planning, `split_and_save_layers`, `check_space`, `link_or_copy_file`, `find_or_create_local_splitted_path` | done (safetensors; uncompressed, 4-bit, 8-bit) | `crates/aeroxide/src/{plan,split}.rs` unit tests; parity runs split real checkpoints |
| `airllm/persist/safetensor_model_persister.py` | done | `split::layer_saved`, same file layout |
| `airllm/airllm_base.py` streaming + prefetch | done (CPU) | `bench/parity.py` |
| Llama / Qwen2 / Qwen3 decoders (transformers) | done | parity: TinyLlama-1.1B, Llama-3.2-1B, Qwen2.5-0.5B, Qwen3-0.6B, and tiny variants (linear/llama3 RoPE, biases, windows) |
| Mistral decoder | done | tiny Mistral, 16-token window, GELU |
| GLM / GLM-4 / InternLM3 | done | AirLLM directly |
| ChatGLM 2/3, InternLM 1/2, Baichuan 1/2 | done | AirLLM on the equal built-in (ADR-017); Baichuan 13B via ref_alibi.py |
| Mixtral, Qwen2/3-MoE, DeepSeek-V2/V3, Kimi K2, FP8 | done | transformers (ADR-014, ADR-015) |
| Kimi K3 | deferred (ADR-016) | |
| generation (transformers `generate`) | done | parity, `sample.rs` tests |
| compression (bitsandbytes 4/8-bit) | done | byte-equal to bitsandbytes (ADR-018) |
| LoRA training (`airllm_lora.py`) | done for dense models | ref_lora.py (ADR-019) |
| Mac path (MLX) | Metal/Accelerate build, CPU tested on Apple silicon CI (ADR-020) | |
| CUDA | builds, untested (ADR-004) | |
| RLHF, anima research code, Qwen3.5 / Qwen3.8-Flash-Next (vision, gated delta-net, n-gram tables) | out of scope (ADR-002) | |

No claims are open.
