#!/usr/bin/env python3
"""Build 5 groups of 13 HumanEval prompts each, purely by random sampling
-- no entropy measurement or stratification involved anywhere in their
construction (unlike entropy_bins_45.json, whose bins were built by
measuring per-prompt entropy and sorting into strata). Non-overlapping,
random.seed(7) over range(256), shuffled then sliced into 5 chunks of 13.

Same 13-prompts-per-bin shape as entropy_bins_45.json purely for
script-compatibility (matches N=16's per-cell prompt-pool size in every
other sweep in this series) -- NOT because these groups are meant to
represent any entropy stratum.
"""
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    all_prompts = json.load(f)

random.seed(7)
pool = list(range(len(all_prompts)))
random.shuffle(pool)

GROUPS = 5
PER_GROUP = 13

bins = []
for i in range(GROUPS):
    idxs = sorted(pool[i * PER_GROUP:(i + 1) * PER_GROUP])
    bins.append({
        "bin_idx": i,
        "prompt_idxs": idxs,
        "prompts": [all_prompts[j] for j in idxs],
    })

out_path = os.path.join(ROOT, "results", "random_humaneval_bins_5.json")
with open(out_path, "w") as f:
    json.dump({"bins": bins}, f, indent=2)

print(f"saved {GROUPS} random groups of {PER_GROUP} HumanEval prompts to {out_path}")
for b in bins:
    print(f"  group {b['bin_idx']}: prompt indices {b['prompt_idxs']}")
