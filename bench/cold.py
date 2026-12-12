"""Time generation with the split files evicted from the page cache before every run.

    python bench/cold.py <aeroxide binary> <model dir> <work dir> [new tokens]

Streaming a model larger than RAM reads every layer from disk on every token; evicting the split
(posix_fadvise DONTNEED, no root needed) reproduces that on a small model. Runs AirLLM (uncompressed;
its compression needs CUDA) and Aeroxide uncompressed, 8-bit and 4-bit. Prints a Markdown table.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ax, model, work = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
n = sys.argv[4] if len(sys.argv) > 4 else "10"
prompt = "The capital of France is"
here = Path(__file__).resolve().parent


def evict(d):
    for f in Path(d).rglob("*"):
        if f.is_file():
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)


def size(d):
    return sum(f.stat().st_size for f in Path(d).rglob("*.safetensors")) / 2**20


rows = []
air_split = work / "airllm"
subprocess.run([sys.executable, str(here / "airllm_reference.py"), str(model), prompt, "1", str(air_split)],
               check=True, capture_output=True)
evict(air_split)
evict(model)
r = json.loads(subprocess.run([sys.executable, str(here / "airllm_reference.py"), str(model), prompt, n,
                               str(air_split)], check=True, capture_output=True, text=True).stdout.splitlines()[-1])
rows.append(("AirLLM", "none", size(air_split), r["generate_s"], r["peak_rss_mib"]))
for comp in ["none", "8bit", "4bit"]:
    d = work / f"aeroxide-{comp}"
    extra = [] if comp == "none" else ["--compression", comp]
    subprocess.run([ax, "split", str(model), "--split-dir", str(d), *extra], check=True, capture_output=True)
    evict(d)
    evict(model)
    out = subprocess.run([ax, "generate", str(model), "--split-dir", str(d), "-p", prompt, "-n", n, "--json", *extra],
                         check=True, capture_output=True, text=True).stdout
    j = json.loads(out.splitlines()[-1])
    rows.append(("Aeroxide", comp, size(d), j["generate_s"], j["peak_rss_mib"]))

print(f"| Engine | Compression | Split size MiB | {n} tokens, cold cache (s) | Peak RSS MiB |")
print("| --- | --- | ---: | ---: | ---: |")
for e, c, s, t, m in rows:
    print(f"| {e} | {c} | {s:.0f} | {t:.2f} | {m:.0f} |")
