#!/usr/bin/env python3
"""Test-set variant of build_entropy_bins_45.py -- pools
prompt_difficulty_{gsm8k,humaneval,alpaca}_test.json (calibrated from the
HELD-OUT prompt pools, see scripts/build_test_pools.py and
scripts/calibrate_prompt_difficulty_test.py) into 45 bins, same sort/split
pattern as the training bins. This is a genuinely disjoint dataset for
GSM8K/Alpaca (2/3 of the pool); HumanEval is necessarily reused (only 164
unique problems exist total).
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["gsm8k", "humaneval", "alpaca"]
N_BINS = 45

pool = []
for ds in DATASETS:
    with open(os.path.join(ROOT, "results", f"prompt_difficulty_{ds}_test.json")) as f:
        rows = json.load(f)
    with open(os.path.join(ROOT, "prompts", f"prompts_{ds}_test.json")) as f:
        prompts = json.load(f)
    for r in rows:
        pool.append({"h_mean": r["h_mean"], "prompt": prompts[r["prompt_index"]]})

pool.sort(key=lambda r: r["h_mean"])
total = len(pool)
print(f"pooled {total} TEST prompts across {DATASETS}")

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
out_path = os.path.join(ROOT, "results", "entropy_bins_45_test.json")
with open(out_path, "w") as f:
    json.dump(bins, f, indent=2)

print(f"wrote {len(bins)} bins to {out_path}")
print(f"h_mean overall range: [{bins[0]['h_mean_mean']:.4f}, {bins[-1]['h_mean_mean']:.4f}]")
for b in bins:
    print(f"  bin {b['bin_idx']:2d}: n={b['n_prompts']:2d} h_mean_mean={b['h_mean_mean']:.4f} range={b['h_mean_range']}")
