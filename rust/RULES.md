# Port rules

Behavior the port must keep exactly, learned from corrections. Every agent prompt rust-anything writes includes these rules. Edit them by hand, or add one with `rust-anything rules --add`.

- Generation must apply the model's generation_config.json processors (repetition penalty etc.) exactly as transformers generate() does, even when greedy.
