"""Run the original AirLLM on a model and print its tokens, timing, peak RSS and last-token logits.

    python bench/airllm_reference.py <model path or repo id> "<prompt>" <new tokens> <split dir> [out.json]

With AEROXIDE_REFERENCE=transformers it runs plain transformers instead (the code AirLLM wraps),
for architectures that AirLLM cannot load with transformers 5 (MoE checkpoints, see ADR-014).
"""
import json, resource, sys, time

import os

import torch

model_id, prompt, n, split_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
out_path = sys.argv[5] if len(sys.argv) > 5 else None
torch.manual_seed(0)
t0 = time.time()
if os.environ.get("AEROXIDE_REFERENCE") == "transformers":
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.tokenizer = AutoTokenizer.from_pretrained(model_id)
else:
    from airllm import AutoModel

    model = AutoModel.from_pretrained(model_id, device="cpu", dtype=torch.float32,
                                      layer_shards_saving_path=split_dir, max_seq_len=512,
                                      clean_memory_per_layer=False)
t_init = time.time() - t0
ids = model.tokenizer(prompt, return_tensors="pt").input_ids
with torch.no_grad():
    t1 = time.time()
    out = model.generate(ids, max_new_tokens=n, do_sample=False, use_cache=True,
                         return_dict_in_generate=True, output_scores=True)
    t_gen = time.time() - t1
new = out.sequences[0, ids.shape[1]:].tolist()
result = {
    "ids": ids[0].tolist(),
    "new_tokens": new,
    "text": model.tokenizer.decode(new, skip_special_tokens=True),
    "init_s": t_init,
    "generate_s": t_gen,
    "tok_per_s": len(new) / t_gen,
    "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    "first_logits": out.scores[0][0].tolist(),
}
print(json.dumps({k: v for k, v in result.items() if k != "first_logits"}))
if out_path:
    json.dump(result, open(out_path, "w"))
