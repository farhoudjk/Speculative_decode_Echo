#!/usr/bin/env python3
"""Pool only the hardest-tier prompts (top N per-request-h_mean bins) from
both the training and test 45-bin sets, to force more natural coverage of
batches with batch_h_mean > entropy_gate_h_cutoff (1.8222) during
calibration. Regular random sampling across the full entropy range rarely
produces a batch whose MEAN crosses that high a threshold (needs most/all
rows in the batch to independently be hard), so restricting the draw pool
to already-hard individual prompts raises the batch mean without changing
anything about how entropy_gate itself works.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP_N_BINS = 6

pool = []
for fname in ["entropy_bins_45.json", "entropy_bins_45_test.json"]:
    with open(os.path.join(ROOT, "results", fname)) as f:
        bins = json.load(f)
    for b in bins[-TOP_N_BINS:]:
        pool.extend(b["prompts"])

print(f"pooled {len(pool)} hardest-tier prompts from top {TOP_N_BINS} bins x 2 pools")

out_path = os.path.join(ROOT, "prompts", "prompts_hardest_tier.json")
with open(out_path, "w") as f:
    json.dump(pool, f, indent=2)
print(f"wrote {out_path}")
