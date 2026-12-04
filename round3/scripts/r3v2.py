#!/usr/bin/env python3
"""round3_runs.py with HEDGE re-tuned per user: every HEDGE-family arm
(hedge, hedge_noecho, latch) gets entropy_gate_h_cutoff = H_STAR and, unless
--K is passed, exit window K_DEF. round3_runs.py itself is unchanged.
Run from the repo root: python /home/ubuntu/sglang_work/r3v2.py <round3 args>
"""
import os
import sys

sys.path.insert(0, os.getcwd())
import round3_runs as R  # noqa: E402

H_STAR = 1.6
K_DEF = 2
_orig = R.control_for


def control_for(arm, model, depth, K=None, sigma=None, echo_pool=None):
    if arm in ("hedge", "hedge_noecho", "latch") and K is None:
        K = K_DEF
    cfg = _orig(arm, model, depth, K, sigma, echo_pool)
    if arm in ("hedge", "hedge_noecho", "latch"):
        cfg["entropy_gate_h_cutoff"] = H_STAR
    return cfg


R.control_for = control_for
R.main()
