#!/usr/bin/env python3
"""Pool ALL calibrated prompts so far -- training (prompt_difficulty_{ds}.json,
576 total, from prompts_{ds}.json) AND held-out test (prompt_difficulty_
{ds}_test.json, 576 total, from prompts_{ds}_test.json) -- into 100 bins by
h_mean, same sort/split pattern as the 45-bin builds. 1152 total prompts /
100 bins ~= 11-12 prompts/bin, close to the previous ~13/bin density.

This pool mixes prompts that were previously split into disjoint train/test
sets -- fine here since this 100-bin sweep is a NEW standalone measurement
(n=1, not n=16), not a re-evaluation of entropy_v10's fit, so the earlier
train/test separation concern doesn't apply to this run.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["gsm8k", "humaneval", "alpaca"]
N_BINS = 100

pool = []
for ds in DATASETS:
    with open(os.path.join(ROOT, "results", f"prompt_difficulty_{ds}.json")) as f:
        rows = json.load(f)
    with open(os.path.join(ROOT, "prompts", f"prompts_{ds}.json")) as f:
        prompts = json.load(f)
    for r in rows:
        pool.append({"h_mean": r["h_mean"], "prompt": prompts[r["prompt_index"]]})

    with open(os.path.join(ROOT, "results", f"prompt_difficulty_{ds}_test.json")) as f:
        rows_t = json.load(f)
    with open(os.path.join(ROOT, "prompts", f"prompts_{ds}_test.json")) as f:
        prompts_t = json.load(f)
    for r in rows_t:
        pool.append({"h_mean": r["h_mean"], "prompt": prompts_t[r["prompt_index"]]})

pool.sort(key=lambda r: r["h_mean"])
total = len(pool)
print(f"pooled {total} prompts (train+test combined) across {DATASETS}")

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
out_path = os.path.join(ROOT, "results", "entropy_bins_100.json")
with open(out_path, "w") as f:
    json.dump(bins, f, indent=2)

print(f"wrote {len(bins)} bins to {out_path}")
print(f"h_mean overall range: [{bins[0]['h_mean_mean']:.4f}, {bins[-1]['h_mean_mean']:.4f}]")
