# Port map: Aeroxide

1 of 4 units have a Rust port; no original changed since it was recorded.

| Stage | Done | Progress |
| --- | ---: | --- |
| Ported | 1 of 4 units | `█████░░░░░░░░░░░░░░░` 25% |
| Recorded | 1 of 1 port | `████████████████████` 100% |
| Matching the original | 1 of 1 port | `████████████████████` 100% |
| Gate passed | 1 of 1 port | `████████████████████` 100% |
| Switched on | 0 of 1 port | `░░░░░░░░░░░░░░░░░░░░` 0% |

**Next:** `airllm/utils.py` (gate passed): switch it on with `rust-anything enable rust/split-plan-rs`.

## Ports

| Unit | Crate | Status | Cases | Last diff | Last gate | Next step |
| --- | --- | --- | ---: | ---: | --- | --- |
| [`airllm/utils.py`](../airllm/utils.py) | [`rust/split-plan-rs`](../rust/split-plan-rs) | gate passed | 202 | 202/202 | passed | switch it on with `rust-anything enable rust/split-plan-rs` |

## Not ported yet

In the order `analyze` suggests.

| Unit | Status | Lines | Exports | Readiness |
| --- | --- | ---: | ---: | ---: |
| [`airllm/persist/`](../airllm/persist/) | ready | 103 | 4 | 76 |
| [`bench/`](../bench/) | ready | 177 | 2 | 75 |
| [`tests_reference/`](../tests_reference/) | ready | 0 | 0 | 100 |

## Port details

### `airllm/utils.py` in `rust/split-plan-rs`

- **Status:** gate passed
- **Next step:** switch it on with `rust-anything enable rust/split-plan-rs`
- **Source:** [`airllm/utils.py`](../airllm/utils.py)
- **Crate:** [`rust/split-plan-rs`](../rust/split-plan-rs), Python (`pyo3`): [`src/port.rs`](../rust/split-plan-rs/src/port.rs), [`cases.jsonl`](../rust/split-plan-rs/cases.jsonl), [`rust-anything.json`](../rust/split-plan-rs/rust-anything.json)
- **Recording:** 202 cases, 27.3 KB
- **Original:** unchanged
- **Last diff:** 202/202 cases match, 2026-12-12
- **Last gate:** passed, 202/202 cases match, 2026-12-12
- **Speed:** not measured (`rust-anything report` measures it)
- **In Rust:** `cpu_resident_module_names`, `layer_owner`
- **Kept in the original:** `save_quant_state_to_dict`, `clean_memory`, `default_device`, `uncompress_layer_state_dict`, `merge_ngram_embedding_shards`, `load_merged_ngram_embedding`, `ngram_mmap_exists`, `persist_ngram_mmap`, `open_ngram_mmap_table`, `layer_tensor_names`, `load_layer_subset`, `load_layer`, `check_space`, `compress_layer_state_dict`, `remove_real_and_linked_file`, `link_or_copy_file`, `split_and_save_layers`, `find_or_create_local_splitted_path`, `NotEnoughSpaceException`, `MmapEmbedding`
- **Switched on:** no
- **Last change:** none

Regenerate with `rust-anything map --write`. Commit this file: when the original changes upstream, the next map marks every port whose recording it outdated.
