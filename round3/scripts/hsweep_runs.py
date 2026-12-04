#!/usr/bin/env python3
"""Wrapper around round3_runs.py: each HEDGE arm is repeated for every H* in
HSTARS (env, comma-separated), with entropy_gate_h_cutoff overridden and the
tag suffixed _H<value>. All other behaviour is round3_runs.py unchanged.
Run from the repo root: python /home/ubuntu/sglang_work/hsweep_runs.py closed ...
"""
import os
import sys

sys.path.insert(0, os.getcwd())
import round3_runs as R  # noqa: E402

HSTARS = [float(x) for x in os.environ["HSTARS"].split(",")]
_orig = R.expand_arms


def expand(a, depth):
    out = []
    for arm, cfg, tag in _orig(a, depth):
        if arm == "hedge":
            for h in HSTARS:
                c = dict(cfg)
                c["entropy_gate_h_cutoff"] = h
                out.append((arm, c, f"{tag}_H{h}"))
        else:
            out.append((arm, cfg, tag))
    return out


R.expand_arms = expand
R.main()
