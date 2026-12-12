"""Make small random-weight checkpoints that reach the code paths real small models do not.

    python bench/make_tiny.py <out dir> <Llama tokenizer dir (32000 tokens)> <Qwen2 tokenizer dir>

Each model gets the tokenizer, a random float32 safetensors checkpoint split over several shards,
and a generation config that turns on the processors Aeroxide implements.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import (LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM,
                          Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM)

out, tok_dir, qwen_tok_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
common = dict(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
              bos_token_id=1, eos_token_id=2)
models = {
    # Sliding window shorter than the long prompt, GELU, untied head.
    "tiny-mistral-window": (MistralForCausalLM, MistralConfig(
        **common, sliding_window=16, hidden_act="gelu")),
    # Windows only on layers >= max_window_layers.
    # (transformers gives qwen2 models a Qwen2 tokenizer class, so this one gets Qwen's tokenizer.)
    "tiny-qwen2-window": (Qwen2ForCausalLM, Qwen2Config(
        **{**common, "vocab_size": 151936, "bos_token_id": 151643, "eos_token_id": 151643},
        use_sliding_window=True, sliding_window=16, max_window_layers=2)),
    # Linear RoPE scaling, attention and MLP biases.
    "tiny-llama-linear-bias": (LlamaForCausalLM, LlamaConfig(
        **common, attention_bias=True, mlp_bias=True,
        rope_scaling={"rope_type": "linear", "factor": 4.0})),
    # llama3 RoPE scaling, tied head.
    "tiny-llama3-tied": (LlamaForCausalLM, LlamaConfig(
        **common, tie_word_embeddings=True, rope_theta=500000.0,
        rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                      "high_freq_factor": 4.0, "original_max_position_embeddings": 64})),
    # q/k norms, explicit head_dim.
    "tiny-qwen3": (Qwen3ForCausalLM, Qwen3Config(**common, head_dim=32)),
}
for name, (cls, cfg) in models.items():
    torch.manual_seed(0)
    model = cls(cfg).to(torch.float32)
    # Larger weights than the default init, so the next token is not a near tie.
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(8.0 if p.dim() > 1 else 1.0)
    d = out / name
    model.save_pretrained(d, safe_serialization=True, max_shard_size="4MB")
    gen = {"bos_token_id": cfg.bos_token_id, "eos_token_id": cfg.eos_token_id, "repetition_penalty": 1.05,
           "no_repeat_ngram_size": 4, "min_new_tokens": 3}
    (d / "generation_config.json").write_text(json.dumps(gen))
    src = qwen_tok_dir if cfg.model_type == "qwen2" else tok_dir
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
              "vocab.json", "merges.txt"]:
        if (src / f).exists():
            shutil.copy(src / f, d / f)
    print(d)
