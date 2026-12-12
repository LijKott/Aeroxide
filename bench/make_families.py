"""Small checkpoints for the families that ship their own model code (ChatGLM, InternLM 1/2,
Baichuan), each paired with the transformers built-in model it is equal to.

    python bench/make_families.py <out dir> <Llama tokenizer dir (32000 tokens)>

For each family this writes `<name>` (the family's own layout and config, which Aeroxide runs) and
`<name>-ref` (the same weights as a transformers built-in model, which the reference runs). The
families' own code is not run: the layouts below follow their modeling files as published:
  ChatGLM  (THUDM/chatglm3-6b modeling_chatglm.py): query_key_value = [q; k; v], dense_h_to_4h =
           [gate; up], RoPE on the first half of each head in interleaved pairs = transformers `glm`.
  InternLM (internlm/internlm-chat-7b): Llama names, bias on q/k/v/o, dynamic NTK RoPE.
  InternLM2 (internlm/internlm2_5-7b-chat): wqkv grouped per key/value head [q heads, k, v].
  Baichuan (baichuan-inc/Baichuan2-7B-Chat): W_pack = [q; k; v]; Baichuan 2 normalizes the
           head's rows (NormHead), so the reference gets the normalized head.
Baichuan 13B (ALiBi) has no built-in equal; see bench/ref_alibi.py.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import (AutoModelForCausalLM, GlmConfig, Glm4Config, LlamaConfig)
from transformers.models.internlm3.configuration_internlm3 import InternLM3Config

out, tok_dir = Path(sys.argv[1]), Path(sys.argv[2])
common = dict(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
              bos_token_id=1, eos_token_id=2, pad_token_id=0)
GEN = {"bos_token_id": 1, "eos_token_id": 2, "repetition_penalty": 1.05}


def build(cfg):
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg).to(torch.float32)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(8.0 if p.dim() > 1 else 1.0)
        for n, p in m.named_parameters():
            if n.endswith(".bias"):
                p.copy_(torch.randn_like(p) * 0.5)
    return m


def finish(d, config, tensors):
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, d / "model.safetensors",
              metadata={"format": "pt"})
    (d / "config.json").write_text(json.dumps(config, indent=2))
    (d / "generation_config.json").write_text(json.dumps(GEN))
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"]:
        if (tok_dir / f).exists():
            shutil.copy(tok_dir / f, d / f)
    print(d)


def save_ref(name, model):
    d = out / f"{name}-ref"
    model.save_pretrained(d, safe_serialization=True)
    (d / "generation_config.json").write_text(json.dumps(GEN))
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"]:
        if (tok_dir / f).exists():
            shutil.copy(tok_dir / f, d / f)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# Built-in families: Aeroxide and the reference run the same directory.
for name, cfg in {
    "tiny-glm": GlmConfig(**common, head_dim=16),
    "tiny-glm4": Glm4Config(**common, head_dim=16),
    "tiny-internlm3": InternLM3Config(**common, qkv_bias=True, bias=True),
}.items():
    save_ref(name, build(cfg))
    shutil.copytree(out / f"{name}-ref", out / name, dirs_exist_ok=True)
    print(out / name)

# ChatGLM <- glm
m = build(GlmConfig(**common, head_dim=16, rope_theta=50000.0))
sd = save_ref("tiny-chatglm", m)
c = m.config
t = {"transformer.embedding.word_embeddings.weight": sd["model.embed_tokens.weight"],
     "transformer.encoder.final_layernorm.weight": sd["model.norm.weight"],
     "transformer.output_layer.weight": sd["lm_head.weight"]}
for i in range(c.num_hidden_layers):
    p, q = f"model.layers.{i}.", f"transformer.encoder.layers.{i}."
    t[q + "input_layernorm.weight"] = sd[p + "input_layernorm.weight"]
    t[q + "post_attention_layernorm.weight"] = sd[p + "post_attention_layernorm.weight"]
    t[q + "self_attention.query_key_value.weight"] = torch.cat(
        [sd[p + f"self_attn.{x}_proj.weight"] for x in "qkv"])
    t[q + "self_attention.query_key_value.bias"] = torch.cat(
        [sd[p + f"self_attn.{x}_proj.bias"] for x in "qkv"])
    t[q + "self_attention.dense.weight"] = sd[p + "self_attn.o_proj.weight"]
    t[q + "mlp.dense_h_to_4h.weight"] = sd[p + "mlp.gate_up_proj.weight"]
    t[q + "mlp.dense_4h_to_h.weight"] = sd[p + "mlp.down_proj.weight"]
finish(out / "tiny-chatglm", {
    "model_type": "chatglm", "architectures": ["ChatGLMModel"], "num_layers": c.num_hidden_layers,
    "padded_vocab_size": c.vocab_size, "hidden_size": c.hidden_size, "ffn_hidden_size": c.intermediate_size,
    "kv_channels": 16, "num_attention_heads": c.num_attention_heads, "multi_query_attention": True,
    "multi_query_group_num": c.num_key_value_heads, "layernorm_epsilon": c.rms_norm_eps, "rmsnorm": True,
    "rope_ratio": 5.0, "add_qkv_bias": True, "add_bias_linear": False, "post_layer_norm": True,
    "apply_residual_connection_post_layernorm": False, "eos_token_id": 2, "bos_token_id": 1}, t)


def llama_parts(sd, i):
    p = f"model.layers.{i}."
    return {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}


# InternLM (v1) <- llama with q/k/v/o bias and dynamic NTK (short max_position to exercise it)
lc = dict(common, num_key_value_heads=4, max_position_embeddings=64)
m = build(LlamaConfig(**lc, attention_bias=True,
                      rope_scaling={"rope_type": "dynamic", "factor": 1.0}))
sd = save_ref("tiny-internlm", m)
finish(out / "tiny-internlm", {
    "model_type": "internlm", "architectures": ["InternLMForCausalLM"], "bias": True,
    "rotary": {"base": 10000, "type": "dynamic"}, "vocab_size": 32000, "hidden_size": 64,
    "intermediate_size": 128, "num_hidden_layers": 3, "num_attention_heads": 4,
    "max_position_embeddings": 64, "rms_norm_eps": m.config.rms_norm_eps, "hidden_act": "silu",
    "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False}, sd)

# InternLM2 <- llama with GQA and dynamic NTK factor 2
lc2 = dict(common, max_position_embeddings=64)
m = build(LlamaConfig(**lc2, rope_scaling={"rope_type": "dynamic", "factor": 2.0}))
sd = save_ref("tiny-internlm2", m)
nh, nkv, hd = 4, 2, 16
g = nh // nkv
t = {"model.tok_embeddings.weight": sd["model.embed_tokens.weight"], "model.norm.weight": sd["model.norm.weight"],
     "output.weight": sd["lm_head.weight"]}
for i in range(3):
    lp = llama_parts(sd, i)
    q = lp["self_attn.q_proj.weight"].view(nkv, g, hd, -1)
    k = lp["self_attn.k_proj.weight"].view(nkv, 1, hd, -1)
    v = lp["self_attn.v_proj.weight"].view(nkv, 1, hd, -1)
    p = f"model.layers.{i}."
    t[p + "attention.wqkv.weight"] = torch.cat([q, k, v], dim=1).reshape(-1, 64)
    t[p + "attention.wo.weight"] = lp["self_attn.o_proj.weight"]
    t[p + "feed_forward.w1.weight"] = lp["mlp.gate_proj.weight"]
    t[p + "feed_forward.w3.weight"] = lp["mlp.up_proj.weight"]
    t[p + "feed_forward.w2.weight"] = lp["mlp.down_proj.weight"]
    t[p + "attention_norm.weight"] = lp["input_layernorm.weight"]
    t[p + "ffn_norm.weight"] = lp["post_attention_layernorm.weight"]
finish(out / "tiny-internlm2", {
    "model_type": "internlm2", "architectures": ["InternLM2ForCausalLM"], "bias": False,
    "vocab_size": 32000, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 3,
    "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 64,
    "rms_norm_eps": m.config.rms_norm_eps, "hidden_act": "silu", "rope_theta": 10000,
    "rope_scaling": {"type": "dynamic", "factor": 2.0}, "bos_token_id": 1, "eos_token_id": 2,
    "tie_word_embeddings": False}, t)

# Baichuan 2 (7B layout) <- llama MHA; reference head normalized, Baichuan head as stored
m = build(LlamaConfig(**dict(common, num_key_value_heads=4)))
with torch.no_grad():
    raw_head = m.lm_head.weight.detach().clone()
    m.lm_head.weight.copy_(torch.nn.functional.normalize(raw_head))
sd = save_ref("tiny-baichuan2", m)
t = {k: v for k, v in sd.items() if "self_attn.q_proj" not in k and "self_attn.k_proj" not in k
     and "self_attn.v_proj" not in k}
t["lm_head.weight"] = raw_head
for i in range(3):
    p = f"model.layers.{i}."
    t[p + "self_attn.W_pack.weight"] = torch.cat([sd[p + f"self_attn.{x}_proj.weight"] for x in "qkv"])
d = out / "tiny-baichuan2"
finish(d, {"model_type": "baichuan", "architectures": ["BaichuanForCausalLM"], "vocab_size": 32000,
           "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 3, "num_attention_heads": 4,
           "max_position_embeddings": 1024, "rms_norm_eps": m.config.rms_norm_eps, "hidden_act": "silu",
           "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False}, t)
# Fixture: Aeroxide tells Baichuan variants apart by reading these markers in modeling_baichuan.py.
(d / "modeling_baichuan.py").write_text("# test fixture: Baichuan 2 7B layout\nclass NormHead: ...\n")
