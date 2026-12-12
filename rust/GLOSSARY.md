# Glossary

| AirLLM term | Meaning | Aeroxide name |
| --- | --- | --- |
| `layer_names_dict` | module names of an architecture (embed, layer prefix, norm, lm_head) | `plan::LayerNames` |
| layer / shard | one module's weights in its own file | module, `split::layer_file` |
| `splitted_model` | directory of per-module files | `split::SPLIT_DIR` |
| `split_and_save_layers` | write the per-module files | `split::split_and_save_layers` |
| `find_or_create_local_splitted_path` | local path or HF download, then split | `split::resolve_checkpoint` + `split_and_save_layers` |
| `layer_owner` | longest matching module prefix of a tensor name | `plan::layer_owner` |
| passthrough | a source shard holding exactly one module, linked not copied | `plan::passthrough` |
| `ModelPersister` / `.done` marker | how a saved module is detected | `split::layer_saved` |
| prefetching | loading the next module while the current runs | loader thread in `engine::Aeroxide::forward` |
| `AirLLMBaseModel` | the streaming model | `engine::Aeroxide` |
| `generation_config` | sampling defaults of the checkpoint | `sample::GenerationConfig` |
