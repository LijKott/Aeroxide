#!/usr/bin/env bash
# Every parity group, small models only (minutes on a laptop CPU). Needs a Python environment with
# torch, transformers, bitsandbytes and AirLLM; pass its python as $PY.
#   PY=~/.venvs/aeroxide-ref/bin/python bench/regress.sh <work dir>
set -euo pipefail
PY=${PY:-python}
W=${1:?work dir}
B=$(cd "$(dirname "$0")" && pwd)
AX=${AX:-$B/../target/release/aeroxide}
TOK=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('TinyLlama/TinyLlama-1.1B-Chat-v1.0', allow_patterns=['tokenizer*','special_tokens_map.json']))")
QTOK=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-0.5B-Instruct', allow_patterns=['tokenizer*','vocab.json','merges.txt']))")
mkdir -p "$W"
[ -d "$W/tiny" ] || $PY "$B/make_tiny.py" "$W/tiny" "$TOK" "$QTOK"
[ -d "$W/tiny/tiny-deepseek-v3-fp8" ] || $PY "$B/make_fp8.py" "$W/tiny/tiny-deepseek-v3" "$W/tiny/tiny-deepseek-v3-fp8" 8
[ -d "$W/fam" ] || { $PY "$B/make_families.py" "$W/fam" "$TOK"; $PY "$B/ref_alibi.py" make "$W/fam/tiny-baichuan13b" "$TOK"; }
P() { $PY "$B/parity.py" --aeroxide "$AX" --work "$W/run" --out "$W/$1.md" "${@:2}"; }
P dense $(for m in mistral-window qwen2-window llama-linear-bias llama3-tied qwen3 qwen3-yarn; do echo --model "$W/tiny/tiny-$m"; done) --model Qwen/Qwen2.5-0.5B-Instruct
P moe --reference transformers $(for m in mixtral qwen2-moe qwen3-moe deepseek-v2 deepseek-v2-group deepseek-v3 deepseek-v3-fp8; do echo --model "$W/tiny/tiny-$m"; done)
P glm --model "$W/fam/tiny-glm" --model "$W/fam/tiny-glm4" --model "$W/fam/tiny-internlm3"
P families $(for m in chatglm internlm internlm2 baichuan2; do echo --model "$W/fam/tiny-$m=$W/fam/tiny-$m-ref"; done)
P alibi --reference alibi --model "$W/fam/tiny-baichuan13b"
for c in 4bit 8bit; do
  $PY "$B/check_compression.py" "$AX" "$W/tiny/tiny-qwen3" "$W/comp-$c" "$c"
  P "compressed-$c" --aeroxide-arg=--compression=$c --model "$W/tiny/tiny-qwen3=$W/comp-$c/reference"
done
mkdir -p "$W/lora"
printf '%s\n' '{"prompt": "What is the capital of France?", "completion": "The capital of France is Paris."}' \
  '{"text": "Rust is a systems programming language focused on safety and speed."}' > "$W/lora/data.jsonl"
$PY "$B/ref_lora.py" "$W/tiny/tiny-qwen3" "$W/lora/data.jsonl" "$W/lora/ref" 3 1e-3 4 8 64 > "$W/lora/ref.log"
"$AX" train "$W/tiny/tiny-qwen3" --split-dir "$W/lora/split" --data "$W/lora/data.jsonl" --steps 3 --lr 1e-3 \
  --lora-r 4 --lora-alpha 8 --seq-len 64 --init-adapter "$W/lora/ref/init.safetensors" --json > "$W/lora/ax.log"
$PY - "$W/lora/ref.log" "$W/lora/ax.log" <<'PYEOF'
import json, sys
r = [json.loads(l)["loss"] for l in open(sys.argv[1]) if l.startswith("{")]
a = [json.loads(l)["loss"] for l in open(sys.argv[2]) if l.startswith("{")]
d = max(abs(x - y) for x, y in zip(r, a))
print(f"LoRA: {len(r)} steps, max loss difference {d:.2e}")
sys.exit(0 if len(r) == len(a) and d < 1e-4 else 1)
PYEOF
echo "all parity groups passed"
