#!/usr/bin/env python3
"""Pick the echo-pool setting under which HEDGE does best on W6 (n=1).

Score per dir = mean over (model, T) cells of min(log HEDGE/EAGLE3, log HEDGE/ECHO),
each log ratio = mean over all (dataset, group) pairs of per-group-median ratios.
Prints a JSON line; the winner (ties -> pool10) is in "choice".
"""
import json
import math
import sys

sys.path.insert(0, "/home/ubuntu/projects/Speculative_decode_Echo")
import analyze_round3 as A  # noqa: E402

DIRS = {"pool10": "results_round3", "pool8": "results_round3_pool8"}
REPO = "/home/ubuntu/projects/Speculative_decode_Echo/"


def score(path):
    rows = [r for r in A.load(REPO + path + "/closed.jsonl") if r["n"] == 1]
    gm = A.group_medians(rows)
    cells = {}
    for base in ("eagle3", "echo"):
        pr = A.paired(gm, "hedge", base)
        per = {}
        for (m, T, ds, n), L in pr.items():
            per.setdefault((m, T), []).extend(L)
        for k, L in per.items():
            cells.setdefault(k, {})[base] = sum(L) / len(L)
    detail = {f"{m}_T{T}": {b: round(math.exp(v), 4) for b, v in d.items()}
              for (m, T), d in sorted(cells.items())}
    s = sum(min(d.values()) for d in cells.values()) / len(cells)
    return s, detail, len(cells)


out = {}
for name, d in DIRS.items():
    s, det, nc = score(d)
    out[name] = {"score_geo": round(math.exp(s), 4), "cells": nc, "hedge_ratio_vs": det}
choice = "pool8" if out["pool8"]["score_geo"] > out["pool10"]["score_geo"] else "pool10"
out["choice"] = choice
out["out_dir"] = DIRS[choice]
print(json.dumps(out))
