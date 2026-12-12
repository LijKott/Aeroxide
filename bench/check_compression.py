"""Check Aeroxide's 4/8-bit splits against bitsandbytes, the library AirLLM compresses with.

    python bench/check_compression.py <aeroxide binary> <checkpoint dir> <work dir> <4bit|8bit>

1. Splits the checkpoint with `aeroxide split --compression ...` and requires every tensor it wrote
   to equal what AirLLM's `compress_layer_state_dict` stores, computed with bitsandbytes on the CPU:
   codes, absmax, code table and quant state, byte for byte.
2. Writes `<work dir>/reference`: the checkpoint with each compressed weight replaced by
   bitsandbytes' dequantization (to the original dtype for NF4, to float16 for 8-bit, as AirLLM's
   `uncompress_layer_state_dict` does). AirLLM run on it computes what AirLLM runs compressed;
   `bench/parity.py --model ckpt=<work dir>/reference --aeroxide-arg=--compression=4bit` compares.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import bitsandbytes.functional as F
import bitsandbytes.utils as U
import torch
from safetensors.torch import load_file, save_file

aeroxide, ckpt, work, comp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
split_root = work / "split"
subprocess.run([aeroxide, "split", str(ckpt), "--split-dir", str(split_root), "--compression", comp], check=True)
split_dir = split_root / f"splitted_model.{comp}"

original = {}
for f in sorted(ckpt.glob("*.safetensors")):
    original.update(load_file(f))


def expected(k, v):
    if v.dim() < 2:
        return {k: v}
    if comp == "4bit":
        q, s = F.quantize_nf4(v, blocksize=64)
        state = {"quant_type": s.quant_type, "blocksize": s.blocksize,
                 "dtype": str(s.dtype).strip("torch."), "shape": tuple(s.shape)}
        return {k: q, k + ".4bit.absmax": s.absmax, k + ".4bit.quant_map": s.code,
                k + ".4bit.quant_state.bitsandbytes__nf4": U.pack_dict_to_tensor(state)}
    q, s = F.quantize_blockwise(v, blocksize=2048)
    return {k: q, k + ".8bit.absmax": s.absmax, k + ".8bit.code": s.code}


def dequantized(k, v):
    if v.dim() < 2:
        return v
    if comp == "4bit":
        q, s = F.quantize_nf4(v, blocksize=64)
        return F.dequantize_nf4(q, s)
    q, s = F.quantize_blockwise(v, blocksize=2048)
    return F.dequantize_blockwise(q, F.QuantState(absmax=s.absmax, code=s.code, blocksize=2048,
                                                  dtype=torch.float16))


checked, mismatched = 0, []
for f in sorted(split_dir.glob("*.safetensors")):
    got = load_file(f)
    for k in [k for k in got if ".4bit." not in k and ".8bit." not in k]:
        for name, want in expected(k, original[k]).items():
            checked += 1
            if name not in got or got[name].dtype != want.dtype or not torch.equal(
                    got[name].reshape(-1), want.reshape(-1)):
                mismatched.append(name)
print(f"{checked} tensors compared with bitsandbytes, {len(mismatched)} differ")
if mismatched:
    print("first differences:", mismatched[:5])
    sys.exit(1)

ref = work / "reference"
shutil.rmtree(ref, ignore_errors=True)
shutil.copytree(ckpt, ref, ignore=shutil.ignore_patterns("*.safetensors", "splitted_model*"))
for f in sorted(ckpt.glob("*.safetensors")):
    sd = load_file(f)
    save_file({k: dequantized(k, v).to(torch.float32).contiguous() for k, v in sd.items()}, ref / f.name,
              metadata={"format": "pt"})
cfg = json.load(open(ref / "config.json"))
cfg["torch_dtype"] = "float32"
json.dump(cfg, open(ref / "config.json", "w"), indent=2)
print("reference:", ref)
