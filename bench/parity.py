"""Check Aeroxide against the original AirLLM, and time both.

For each model and prompt: run AirLLM (float32, CPU, greedy, its own split) and Aeroxide on the same
input, then require identical generated tokens and next-token scores within the tolerance.
Writes a Markdown table to bench/RESULTS.md.

    python bench/parity.py --aeroxide target/release/aeroxide --work /tmp/aeroxide-parity \
        --model Qwen/Qwen2.5-0.5B-Instruct --model Qwen/Qwen3-0.6B ...
"""
import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Summarize the following text. "
    + " ".join(["The quick brown fox jumps over the lazy dog near the river bank while the sun sets."] * 12),
]


def run(cmd):
    out = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aeroxide", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--new-tokens", type=int, default=20)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--reference", choices=["airllm", "transformers", "alibi"], default="airllm",
                    help="what to compare against (transformers for models AirLLM cannot load, ADR-014)")
    ap.add_argument("--out", default=str(HERE / "RESULTS.md"))
    ap.add_argument("--aeroxide-arg", action="append", default=[],
                    help="extra argument for aeroxide generate/logits/split, e.g. --aeroxide-arg=--compression=4bit")
    ap.add_argument("--keep-splits", action="store_true", help="keep each model's split copies")
    ap.add_argument("--repeat", type=int, default=1, help="time each run this many times, keep the fastest")
    args = ap.parse_args()
    work = Path(args.work)
    os.environ["AEROXIDE_REFERENCE"] = args.reference
    # Baichuan 13B has no built-in equal: compare with the re-implementation in ref_alibi.py.
    ref_script = ([str(HERE / "ref_alibi.py"), "run"] if args.reference == "alibi"
                  else [str(HERE / "airllm_reference.py")])
    work.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    rows, failures = [], []
    for spec in args.model:
        # `model=reference` runs the reference on another checkpoint of the same weights (a family
        # checkpoint and the transformers built-in it equals, see make_families.py).
        model, _, ref_model = spec.partition("=")
        path = model if os.path.isdir(model) else snapshot_download(
            model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
        ref_path = ref_model or path
        tag = model.replace("/", "--").replace(os.sep, "--")
        # Split once with each tool before timing, so no measurement includes the split.
        subprocess.run([args.aeroxide, "split", path, "--split-dir", str(work / f"{tag}-aeroxide"),
                        *args.aeroxide_arg],
                       check=True, capture_output=True)
        run([args.python, *ref_script, ref_path, PROMPTS[0], "1",
             str(work / f"{tag}-airllm")])
        for i, prompt in enumerate(PROMPTS):
            ref_json = work / f"{tag}-{i}-airllm.json"
            ref_cmd = [args.python, *ref_script, ref_path, prompt,
                       str(args.new_tokens), str(work / f"{tag}-airllm"), str(ref_json)]
            ref = min((run(ref_cmd) for _ in range(args.repeat)), key=lambda r: r["generate_s"])
            ref_scores = json.load(open(ref_json))["first_logits"]
            ax_cmd = [args.aeroxide, "generate", path, "--split-dir", str(work / f"{tag}-aeroxide"),
                      "-p", prompt, "-n", str(args.new_tokens), "--json", *args.aeroxide_arg]
            ax = min((run(ax_cmd) for _ in range(args.repeat)), key=lambda r: r["generate_s"])
            lg = run([args.aeroxide, "logits", path, "--split-dir", str(work / f"{tag}-aeroxide"),
                      "-p", prompt, *args.aeroxide_arg])
            ax_scores = [float("-inf") if a is None else a for a in lg["scores"]]
            inf_mismatch = any(math.isinf(a) != math.isinf(b) for a, b in zip(ax_scores, ref_scores))
            diff = math.inf if inf_mismatch else max(
                (abs(a - b) for a, b in zip(ax_scores, ref_scores) if not math.isinf(b)), default=0.0)
            same_ids = ax["ids"] == ref["ids"]
            same_tokens = ax["new_tokens"] == ref["new_tokens"]
            ok = same_ids and same_tokens and diff <= args.tolerance
            if not ok:
                failures.append((model, prompt[:40], same_ids, same_tokens, diff))
            rows.append({
                "model": model, "prompt_tokens": len(ref["ids"]), "ok": ok, "diff": diff,
                "air_s": ref["generate_s"], "ax_s": ax["generate_s"],
                "air_mib": ref["peak_rss_mib"], "ax_mib": ax["peak_rss_mib"],
                "tokens": len(ax["new_tokens"]),
            })
            print(json.dumps(rows[-1]), flush=True)
        if not args.keep_splits:
            for suffix in ("aeroxide", "airllm"):
                shutil.rmtree(work / f"{tag}-{suffix}", ignore_errors=True)

    ref_name = {"airllm": "AirLLM", "transformers": "transformers", "alibi": "ref_alibi.py"}[args.reference]
    lines = [
        f"# Aeroxide vs {ref_name}",
        "",
        f"CPU only, float32 compute, greedy decoding, {args.new_tokens} new tokens, fastest of {args.repeat} runs, both from a warm "
        f"page cache. Machine: {platform.machine()}, {os.cpu_count()} threads. Generated by "
        "`bench/parity.py`.",
        "",
        f"| Model | Prompt tokens | Same tokens, scores within tolerance | Max score diff | {ref_name} s | Aeroxide s | Speed-up | {ref_name} peak RSS MiB | Aeroxide peak RSS MiB |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['prompt_tokens']} | {'yes' if r['ok'] else '**no**'} | {r['diff']:.1e} | "
            f"{r['air_s']:.2f} | {r['ax_s']:.2f} | {r['air_s'] / r['ax_s']:.1f}x | "
            f"{r['air_mib']:.0f} | {r['ax_mib']:.0f} |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    if failures:
        print("FAILURES:", failures)
        sys.exit(1)


if __name__ == "__main__":
    main()
