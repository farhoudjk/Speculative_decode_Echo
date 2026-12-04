#!/usr/bin/env python3
"""round3_runs.py with each HEDGE arm expanded into old gate (sync .item())
and new gate (entropy_gate_v5_async) at every H* in $HSTARS, K=$K_DEF (2).
Tags: hedge_H<h> (old), hedge_async_H<h> (new). round3_runs.py unchanged."""
import os, sys
sys.path.insert(0, os.getcwd())
import round3_runs as R  # noqa: E402
HSTARS = [float(x) for x in os.environ["HSTARS"].split(",")]
K_DEF = int(os.environ.get("K_DEF", "2"))
_ctl = R.control_for
def control_for(arm, model, depth, K=None, sigma=None, echo_pool=None):
    if arm in ("hedge", "hedge_noecho", "latch") and K is None:
        K = K_DEF
    return _ctl(arm, model, depth, K, sigma, echo_pool)
R.control_for = control_for
_orig = R.expand_arms
def expand(a, depth):
    out = []
    for arm, cfg, tag in _orig(a, depth):
        if arm == "hedge":
            for h in HSTARS:
                for asy in (False, True):
                    c = dict(cfg); c["entropy_gate_h_cutoff"] = h
                    if asy:
                        c["entropy_gate_v5_async"] = True
                    out.append((arm, c, f"hedge{'_async' if asy else ''}_H{h}"))
        else:
            out.append((arm, cfg, tag))
    return out
R.expand_arms = expand
R.main()
