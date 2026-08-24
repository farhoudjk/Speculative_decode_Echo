#!/usr/bin/env python3
"""Build a held-out test-set prompt pool, disjoint from the training pool
used for entropy_v10's fit (results/entropy_bins_45.json, drawn from
prompts/prompts_{gsm8k,humaneval,alpaca}.json's first 256 entries each).

GSM8K (7473 train examples) and Alpaca (52002 examples) both have far more
real examples than the 256 already sampled into the training pool, so this
draws a genuinely fresh, non-overlapping slice from each. HumanEval only
has 164 unique problems total -- the existing 256-prompt pool already wraps
it entirely (256 entries, 164 unique) -- so no disjoint HumanEval set is
possible; this reuses the same 256-entry (164-unique) HumanEval pool
unchanged, per explicit user decision (2/3 of the test pool, GSM8K+Alpaca,
is still genuinely fresh).

Output: prompts/prompts_{gsm8k,alpaca}_test.json (256 each, fresh),
prompts/prompts_humaneval_test.json (identical copy of the training pool,
kept under a _test name for the calibration script's uniform interface).
"""
import json, os

from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_PER_DATASET = 256

with open(os.path.join(ROOT, "prompts", "prompts_gsm8k.json")) as f:
    old_gsm = set(json.load(f))
with open(os.path.join(ROOT, "prompts", "prompts_alpaca.json")) as f:
    old_alpaca = set(json.load(f))

# GSM8K: pull from the TRAIN split (existing pool came from train[:256] --
# confirmed via prompt_difficulty_gsm8k.json's used-index range 0-255,
# matching this file's own indexing) to guarantee disjointness by
# construction, not just by text-dedup.
gsm_train = load_dataset("gsm8k", "main", split="train")
fresh_gsm = []
for row in gsm_train:
    q = row["question"]
    if q not in old_gsm:
        fresh_gsm.append(q)
    if len(fresh_gsm) >= N_PER_DATASET:
        break
assert len(fresh_gsm) == N_PER_DATASET, f"only found {len(fresh_gsm)} fresh gsm8k prompts"
assert not (set(fresh_gsm) & old_gsm), "overlap detected in gsm8k test pool"

alpaca_full = load_dataset("tatsu-lab/alpaca", split="train")
fresh_alpaca = []
for row in alpaca_full:
    instr = row["instruction"]
    if row.get("input"):
        continue  # keep the same no-input-field style as the original pool (single instruction string)
    if instr not in old_alpaca:
        fresh_alpaca.append(instr)
    if len(fresh_alpaca) >= N_PER_DATASET:
        break
assert len(fresh_alpaca) == N_PER_DATASET, f"only found {len(fresh_alpaca)} fresh alpaca prompts"
assert not (set(fresh_alpaca) & old_alpaca), "overlap detected in alpaca test pool"

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    humaneval_reused = json.load(f)

with open(os.path.join(ROOT, "prompts", "prompts_gsm8k_test.json"), "w") as f:
    json.dump(fresh_gsm, f, indent=2)
with open(os.path.join(ROOT, "prompts", "prompts_alpaca_test.json"), "w") as f:
    json.dump(fresh_alpaca, f, indent=2)
with open(os.path.join(ROOT, "prompts", "prompts_humaneval_test.json"), "w") as f:
    json.dump(humaneval_reused, f, indent=2)

print(f"wrote {len(fresh_gsm)} fresh gsm8k prompts (disjoint from training pool)")
print(f"wrote {len(fresh_alpaca)} fresh alpaca prompts (disjoint from training pool)")
print(f"wrote {len(humaneval_reused)} humaneval prompts (REUSED from training pool -- only 164 unique problems exist total)")
