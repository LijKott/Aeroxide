"""Reference LoRA training with AirLLM's own pieces, to check `aeroxide train` against.

    python bench/ref_lora.py <model dir> <data file> <out dir> [steps] [lr] [r] [alpha] [seq_len]

Runs a transformers model in float32 with AirLLM's `inject_lora` (its `LoRALinear`), its
`chunked_linear_cross_entropy` on the shifted final hidden states, and `torch.optim.AdamW` over the
LoRA parameters, as `AirLLMLoRA.train_step` does, one example per step from AirLLM's
`load_records` / `encode_record`. AirLLM's own trainer only runs Qwen3.5 / Qwen3.8; the math per
step is the same. Writes `init.safetensors` (the starting adapter, for `aeroxide train
--init-adapter`), `final.safetensors` and `losses.json`.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from airllm.chunked_ce import chunked_linear_cross_entropy
from airllm.lora_data import encode_record, iter_train_items, load_records
from airllm.lora_linear import inject_lora, lora_parameters

model_dir, data, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 4
lr = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
r = int(sys.argv[6]) if len(sys.argv) > 6 else 4
alpha = float(sys.argv[7]) if len(sys.argv) > 7 else 8.0
seq_len = int(sys.argv[8]) if len(sys.argv) > 8 else 64
out.mkdir(parents=True, exist_ok=True)

torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
model.eval()
tok = AutoTokenizer.from_pretrained(model_dir)
layers = model.model.layers
n = inject_lora(layers, r=r, alpha=alpha, device=torch.device("cpu"), dtype=torch.float32)
for name, p in model.named_parameters():
    p.requires_grad_("lora_" in name)


def adapter():
    return {f"model.layers.{k}": v.detach().clone().contiguous()
            for k, v in layers.named_parameters() if "lora_" in k}


save_file(adapter(), out / "init.safetensors")
opt = torch.optim.AdamW(lora_parameters(model), lr=lr, weight_decay=0.0)
losses = []
for step, epoch, rec in iter_train_items(load_records(data), epochs=100, steps=steps):
    ids, mask, labels = encode_record(tok, rec, seq_len, torch.device("cpu"))
    opt.zero_grad(set_to_none=True)
    hidden = model.model(input_ids=ids).last_hidden_state
    loss = chunked_linear_cross_entropy(hidden[:, :-1, :], model.lm_head.weight, labels[:, 1:], chunk_size=4096)
    loss.backward()
    opt.step()
    losses.append({"step": step, "loss": float(loss.detach()), "tokens": ids.shape[1]})
    print(json.dumps(losses[-1]), flush=True)
save_file(adapter(), out / "final.safetensors")
json.dump(losses, open(out / "losses.json", "w"))
print(f"wrapped {n} linears")
