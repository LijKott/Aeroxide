"""Quantize a float checkpoint to fine-grained FP8 (e4m3 weights, float32 `weight_scale_inv` per
BLOCK x BLOCK block), the format of DeepSeek-V3 / R1 and Kimi K2 checkpoints.

    python bench/make_fp8.py <float checkpoint dir> <out dir> [block size, default 8]

Pick a block size that divides every weight dimension: transformers' CPU loader derives the block
from the scale grid and gets partial blocks wrong, while DeepSeek's format (and Aeroxide) uses
fixed blocks with a partial last one.
"""
import json, sys, torch, shutil
from pathlib import Path
from safetensors.torch import load_file, save_file
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
BLOCK = int(sys.argv[3]) if len(sys.argv) > 3 else 8
shutil.copytree(src, dst, dirs_exist_ok=True)
for f in dst.glob("*.safetensors"):
    sd = load_file(f); out = {}
    for k, v in sd.items():
        quant = v.dim() == 2 and ".mlp." in k or "self_attn" in k and v.dim() == 2
        if quant and "gate.weight" not in k and "layernorm" not in k:
            o, i = v.shape; B = BLOCK
            ro, ri = -(-o // B), -(-i // B)
            pad = torch.zeros(ro * B, ri * B); pad[:o, :i] = v.float()
            blk = pad.view(ro, B, ri, B).abs().amax(dim=(1, 3)).clamp(min=1e-12)
            scale = blk / 448.0
            q = (pad / scale.repeat_interleave(B, 0).repeat_interleave(B, 1))[:o, :i].to(torch.float8_e4m3fn)
            out[k] = q; out[k + "_scale_inv"] = scale.float()
        else:
            out[k] = v
    save_file(out, f, metadata={"format": "pt"})
idx = dst / "model.safetensors.index.json"
if idx.exists():
    j = json.load(open(idx)); wm = j["weight_map"]
    for f in dst.glob("*.safetensors"):
        from safetensors import safe_open
        for k in safe_open(f, "pt").keys(): wm[k] = f.name
    json.dump(j, open(idx, "w"))
c = json.load(open(dst / "config.json"))
c["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [BLOCK, BLOCK]}
json.dump(c, open(dst / "config.json", "w"), indent=2)
