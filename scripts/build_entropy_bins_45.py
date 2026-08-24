#!/usr/bin/env python3
"""Pool prompt_difficulty_{gsm8k,humaneval,alpaca}.json (192/dataset, 576
total, from the widened calibration pass) and split into 45 bins by h_mean,
same pattern as results/entropy_bins_15.json (sorted, contiguous, near-equal
size) just at finer granularity -- 576/45 ~= 12-13 prompts/bin, matching the
original 15-bin density (192/15 ~= 12-13/bin).
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["gsm8k", "humaneval", "alpaca"]
N_BINS = 45

pool = []
for ds in DATASETS:
    with open(os.path.join(ROOT, "results", f"prompt_difficulty_{ds}.json")) as f:
        rows = json.load(f)
    with open(os.path.join(ROOT, "prompts", f"prompts_{ds}.json")) as f:
        prompts = json.load(f)
    for r in rows:
        pool.append({"h_mean": r["h_mean"], "prompt": prompts[r["prompt_index"]]})

pool.sort(key=lambda r: r["h_mean"])
total = len(pool)
print(f"pooled {total} prompts across {DATASETS}")

bins = []
base = total // N_BINS
rem = total % N_BINS
idx = 0
for b in range(N_BINS):
    size = base + (1 if b < rem else 0)
    chunk = pool[idx: idx + size]
    idx += size
    hs = [c["h_mean"] for c in chunk]
    bins.append({
        "bin_idx": b,
        "n_prompts": len(chunk),
        "h_mean_range": [min(hs), max(hs)],
        "h_mean_mean": sum(hs) / len(hs),
        "prompts": [c["prompt"] for c in chunk],
    })

assert idx == total
out_path = os.path.join(ROOT, "results", "entropy_bins_45.json")
with open(out_path, "w") as f:
    json.dump(bins, f, indent=2)

print(f"wrote {len(bins)} bins to {out_path}")
print(f"h_mean overall range: [{bins[0]['h_mean_mean']:.4f}, {bins[-1]['h_mean_mean']:.4f}]")
for b in bins:
    print(f"  bin {b['bin_idx']:2d}: n={b['n_prompts']:2d} h_mean_mean={b['h_mean_mean']:.4f} range={b['h_mean_range']}")
