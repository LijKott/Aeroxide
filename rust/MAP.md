# Port map

Goal: AirLLM's layer-streaming inference as a Rust binary and library, faster and leaner than the
original, with the same output. Decisions: [DECISIONS.md](DECISIONS.md) (ADR-001 to ADR-012).
Terms: [GLOSSARY.md](GLOSSARY.md). Measured unit state: `rust-anything map --write` -> PORT_MAP.md.

| Unit | State | Proof |
| --- | --- | --- |
| `airllm/utils.py`: `layer_owner`, `cpu_resident_module_names` | done | `rust/split-plan-rs`: 202/202 cases, gate passes |
| `airllm/utils.py`: split planning, `split_and_save_layers`, `check_space`, `link_or_copy_file`, `find_or_create_local_splitted_path` | done (safetensors, uncompressed) | `crates/aeroxide/src/{plan,split}.rs` unit tests; parity runs split real checkpoints |
| `airllm/persist/safetensor_model_persister.py` | done | `split::layer_saved`, same file layout |
| `airllm/airllm_base.py` streaming + prefetch | done (CPU) | `bench/parity.py` |
| Llama / Qwen2 / Qwen3 decoders (transformers) | done | parity: TinyLlama-1.1B, Llama-3.2-1B, Qwen2.5-0.5B, Qwen3-0.6B, and tiny variants (linear/llama3 RoPE, biases, windows) |
| Mistral decoder | done | tiny random Mistral with a 16-token window and GELU (`bench/make_tiny.py`); no real Mistral checkpoint tested |
| generation (transformers `generate`) | done | parity, `sample.rs` tests |
| compression (bitsandbytes 4/8-bit) | out of scope (ADR-002) | |
| MoE: Mixtral, DeepSeek, Kimi K3, Qwen3.8-Flash-Next | open | |
| ChatGLM, Baichuan, InternLM, Qwen (v1) | open | |
| LoRA training, MLX, RLHF, anima | out of scope (ADR-002) | |
| CUDA | builds, untested (ADR-004) | |

Open question for the user: ADR-012 (split differences where AirLLM writes incomplete files).

No claims are open.
