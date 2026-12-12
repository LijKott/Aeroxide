"""Baichuan 13B (ALiBi) checks: a fixture and an independent PyTorch reference.

    python bench/ref_alibi.py make <out dir> <Llama tokenizer dir>
    python bench/ref_alibi.py run <model dir> "<prompt>" <new tokens> <unused> [out.json]

No transformers built-in model equals Baichuan 13B, and its own code is not run here, so `run` is a
short re-implementation of the forward pass of baichuan-inc/Baichuan2-13B-Chat modeling_baichuan.py:
RMSNorm, W_pack = [q; k; v], scores / sqrt(head_dim) + ALiBi mask (slope_h * j for visible keys,
-inf for future ones, slopes from `_get_interleave`), softmax, o_proj, SiLU MLP, NormHead.
It is weaker evidence than a built-in reference: it checks Aeroxide against a reading of the code,
not against code its authors ran. Greedy decoding, no processors (the fixture sets none).
"""
import json
import math
import resource
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def get_interleave(n):
    def power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * start ** i for i in range(n)]
    if math.log2(n).is_integer():
        return power_of_2(n)
    closest = 2 ** math.floor(math.log2(n))
    return power_of_2(closest) + get_interleave(2 * closest)[0::2][: n - closest]


def make(out, tok_dir):
    torch.manual_seed(0)
    h, inter, layers, heads, vocab = 60, 128, 3, 6, 32000  # 6 heads: not a power of two
    t = {"model.embed_tokens.weight": torch.randn(vocab, h), "model.norm.weight": 1 + 0.1 * torch.randn(h),
         "lm_head.weight": torch.randn(vocab, h)}
    for i in range(layers):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = 1 + 0.1 * torch.randn(h)
        t[p + "post_attention_layernorm.weight"] = 1 + 0.1 * torch.randn(h)
        t[p + "self_attn.W_pack.weight"] = torch.randn(3 * h, h) / 4
        t[p + "self_attn.o_proj.weight"] = torch.randn(h, h) / 4
        t[p + "mlp.gate_proj.weight"] = torch.randn(inter, h) / 4
        t[p + "mlp.up_proj.weight"] = torch.randn(inter, h) / 4
        t[p + "mlp.down_proj.weight"] = torch.randn(h, inter) / 4
    out.mkdir(parents=True, exist_ok=True)
    save_file(t, out / "model.safetensors", metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps({
        "model_type": "baichuan", "architectures": ["BaichuanForCausalLM"], "vocab_size": vocab,
        "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
        "num_attention_heads": heads, "model_max_length": 4096, "rms_norm_eps": 1e-6,
        "hidden_act": "silu", "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False}))
    (out / "generation_config.json").write_text(json.dumps({"bos_token_id": 1, "eos_token_id": 2}))
    (out / "modeling_baichuan.py").write_text(
        "# test fixture: Baichuan 2 13B layout\nclass NormHead: ...\ndef _gen_alibi_mask(): ...\n")
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"]:
        if (tok_dir / f).exists():
            shutil.copy(tok_dir / f, out / f)
    print(out)


def forward(sd, cfg, ids):
    h, heads, eps = cfg["hidden_size"], cfg["num_attention_heads"], cfg["rms_norm_eps"]
    hd = h // heads
    norm = lambda x, w: w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))
    x = sd["model.embed_tokens.weight"][ids]
    n = len(ids)
    slopes = torch.tensor(get_interleave(heads))
    j = torch.arange(n, dtype=torch.float32)
    mask = slopes[:, None, None] * j[None, None, :] + torch.triu(torch.full((n, n), float("-inf")), 1)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        r = norm(x, sd[p + "input_layernorm.weight"])
        q, k, v = (r @ sd[p + "self_attn.W_pack.weight"].T).view(n, 3, heads, hd).permute(1, 2, 0, 3)
        s = q @ k.transpose(-1, -2) / math.sqrt(hd) + mask
        s = torch.max(s, torch.tensor(torch.finfo(s.dtype).min))
        a = (torch.softmax(s, -1) @ v).transpose(0, 1).reshape(n, h)
        x = x + a @ sd[p + "self_attn.o_proj.weight"].T
        r = norm(x, sd[p + "post_attention_layernorm.weight"])
        g = torch.nn.functional.silu(r @ sd[p + "mlp.gate_proj.weight"].T) * (r @ sd[p + "mlp.up_proj.weight"].T)
        x = x + g @ sd[p + "mlp.down_proj.weight"].T
    x = norm(x, sd["model.norm.weight"])
    return x @ torch.nn.functional.normalize(sd["lm_head.weight"]).T


def run(model_dir, prompt, n_new, out_path):
    from tokenizers import Tokenizer
    d = Path(model_dir)
    cfg = json.load(open(d / "config.json"))
    sd = {k: v.float() for k, v in load_file(d / "model.safetensors").items()}
    ids = Tokenizer.from_file(str(d / "tokenizer.json")).encode(prompt).ids
    seq, new, first = list(ids), [], None
    t = time.time()
    with torch.no_grad():
        for _ in range(n_new):
            logits = forward(sd, cfg, seq)[-1]
            first = logits.tolist() if first is None else first
            nxt = int(torch.argmax(logits))
            new.append(nxt)
            seq.append(nxt)
            if nxt == cfg["eos_token_id"]:
                break
    res = {"ids": ids, "new_tokens": new, "text": "", "generate_s": time.time() - t,
           "tok_per_s": len(new) / (time.time() - t),
           "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "first_logits": first}
    print(json.dumps({k: v for k, v in res.items() if k != "first_logits"}))
    if out_path:
        json.dump(res, open(out_path, "w"))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[6] if len(sys.argv) > 6 else None)
