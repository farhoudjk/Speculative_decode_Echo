#!/usr/bin/env python3
"""round3_runs.py with per-model HEDGE calibration (K=2, sigma 0.75 default):
llama H*=1.6, qwen H*=1.2; new no-wait gate (entropy_gate_v5_async) per model
from /home/ubuntu/sglang_work/v3_decision.json. Applies to hedge, hedge_noecho,
latch. round3_runs.py unchanged."""
import json, os, sys
sys.path.insert(0, os.getcwd())
import round3_runs as R  # noqa: E402
H_STAR = {"llama": 1.6, "qwen": 1.2}
K_DEF = 2
DEC = json.load(open("/home/ubuntu/sglang_work/v3_decision.json"))
_orig = R.control_for
def control_for(arm, model, depth, K=None, sigma=None, echo_pool=None):
    fam = arm in ("hedge", "hedge_noecho", "latch")
    if fam and K is None:
        K = K_DEF
    cfg = _orig(arm, model, depth, K, sigma, echo_pool)
    if fam:
        cfg["entropy_gate_h_cutoff"] = H_STAR[model]
        if DEC[model]["use_async"]:
            cfg["entropy_gate_v5_async"] = True
    return cfg
R.control_for = control_for
R.main()
