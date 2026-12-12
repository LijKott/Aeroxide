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
from transformers import (AutoModelForCausalLM, DeepseekV2Config, DeepseekV3Config, LlamaConfig,
                          LlamaForCausalLM, MistralConfig, MistralForCausalLM, MixtralConfig,
                          Qwen2Config, Qwen2ForCausalLM, Qwen2MoeConfig, Qwen3Config,
                          Qwen3ForCausalLM, Qwen3MoeConfig)

out, tok_dir, qwen_tok_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
common = dict(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
              bos_token_id=1, eos_token_id=2)
# Multi-head latent attention has one key/value head per query head.
mla_common = {**common, "num_key_value_heads": common["num_attention_heads"]}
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
    # YaRN scaling on the rotate-half layout.
    "tiny-qwen3-yarn": (Qwen3ForCausalLM, Qwen3Config(
        **common, head_dim=16, rope_scaling={"rope_type": "yarn", "factor": 4.0,
                                             "original_max_position_embeddings": 64})),
    # Mixture of experts.
    "tiny-mixtral": (AutoModelForCausalLM, MixtralConfig(
        **common, num_local_experts=6, num_experts_per_tok=2)),
    "tiny-qwen2-moe": (AutoModelForCausalLM, Qwen2MoeConfig(
        **{**common, "vocab_size": 151936, "bos_token_id": 151643, "eos_token_id": 151643},
        num_experts=6, num_experts_per_tok=2, moe_intermediate_size=48,
        shared_expert_intermediate_size=96, decoder_sparse_step=2, mlp_only_layers=[3])),
    "tiny-qwen3-moe": (AutoModelForCausalLM, Qwen3MoeConfig(
        **common, num_experts=6, num_experts_per_tok=2, moe_intermediate_size=48,
        norm_topk_prob=True)),
    # Multi-head latent attention: greedy routing, no q LoRA, complex RoPE.
    "tiny-deepseek-v2": (AutoModelForCausalLM, DeepseekV2Config(
        **mla_common, n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=48,
        n_shared_experts=1, first_k_dense_replace=1, kv_lora_rank=32, q_lora_rank=None,
        qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16, routed_scaling_factor=1.5)),
    "tiny-deepseek-v2-group": (AutoModelForCausalLM, DeepseekV2Config(
        **mla_common, n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=48,
        n_shared_experts=2, first_k_dense_replace=0, kv_lora_rank=32, q_lora_rank=24,
        qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16, topk_method="group_limited_greedy",
        n_group=4, topk_group=2)),
    # Sigmoid routing with correction bias and groups, interleaved RoPE, YaRN with mscale.
    "tiny-deepseek-v3": (AutoModelForCausalLM, DeepseekV3Config(
        **mla_common, n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=48,
        n_shared_experts=1, first_k_dense_replace=1, kv_lora_rank=32, q_lora_rank=24,
        qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16, n_group=4, topk_group=2,
        rope_scaling={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64,
                      "mscale": 1.0, "mscale_all_dim": 1.0, "beta_fast": 32, "beta_slow": 1})),
}
for name, (cls, cfg) in models.items():
    torch.manual_seed(0)
    model = (cls.from_config(cfg) if cls is AutoModelForCausalLM else cls(cfg)).to(torch.float32)
    # Larger weights than the default init, so the next token is not a near tie.
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(8.0 if p.dim() > 1 else 1.0)
        for n, b in model.named_buffers():
            if n.endswith("e_score_correction_bias"):
                b.copy_(torch.randn_like(b) * 0.1)
    d = out / name
    model.save_pretrained(d, safe_serialization=True, max_shard_size="4MB")
    gen = {"bos_token_id": cfg.bos_token_id, "eos_token_id": cfg.eos_token_id, "repetition_penalty": 1.05,
           "no_repeat_ngram_size": 4, "min_new_tokens": 3}
    (d / "generation_config.json").write_text(json.dumps(gen))
    src = qwen_tok_dir if cfg.model_type in ("qwen2", "qwen2_moe") else tok_dir
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
              "vocab.json", "merges.txt"]:
        if (src / f).exists():
            shutil.copy(src / f, d / f)
    print(d)
