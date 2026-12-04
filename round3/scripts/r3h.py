#!/usr/bin/env python3
"""round3_runs.py with every HEDGE-family arm at H* = $H_STAR, K = $K_DEF (default 2). round3_runs.py unchanged."""
import os, sys
sys.path.insert(0, os.getcwd())
import round3_runs as R  # noqa: E402
H_STAR = float(os.environ["H_STAR"]); K_DEF = int(os.environ.get("K_DEF", "2"))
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
