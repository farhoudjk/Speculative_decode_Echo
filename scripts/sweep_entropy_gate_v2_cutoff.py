"""entropy_gate_v2 cutoff sensitivity probe.

The first mixed-batch smoke run measured entropy_gate_v2 at -86% throughput
vs entropy_gate at the inherited entropy_gate_h_cutoff=1.35. That cutoff was
calibrated for a mechanism where an above-cutoff step still DECODES (the
trivial-verify bypass produces one token); under v2 an above-cutoff row
produces nothing at all, so the same threshold that bypasses 76% of the
measured entropy distribution (results/entropy_bins_45.json: 34 of 45 bins
sit above 1.35) instead STALLS ~76% of row-steps.

This sweeps the cutoff upward to confirm that reading -- throughput should
climb monotonically toward plain echo_full as the cutoff rises past the
distribution and the exclusion rate falls to zero.
"""
import asyncio
import json
import os
import sys
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from smoke_entropy_gate_v2 import build_prompts, coherence_report  # noqa: E402


def set_v2(cutoff, min_kept=1):
    base = {
        "tau": TAU,
        "mvss_quantile": 0.5,
        "tau_floor": 0.02,
        "floor_scale": 0.05,
        "mode": "entropy_gate_v2",
        "budget_depth": 8,
        "entropy_gate_h_cutoff": cutoff,
        "entropy_gate_bypass_enabled": True,
        "entropy_gate_v2_min_kept_rows": min_kept,
    }
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_echo():
    base = {
        "tau": TAU,
        "mvss_quantile": 0.5,
        "tau_floor": 0.02,
        "floor_scale": 0.05,
        "mode": "echo_full",
        "budget_depth": 8,
    }
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt):
    async with s.post(
        URL,
        json={"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": MT}},
    ) as r:
        if r.status != 200:
            return {"error": f"HTTP {r.status}"}
        return await r.json()


async def measure(s, prompts):
    await flush(s)
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p) for p in prompts])
    wall = time.monotonic() - t0
    toks = sum(
        o.get("meta_info", {}).get("completion_tokens", 0) for o in res if "error" not in o
    )
    return toks / wall, len(coherence_report(res)), res


async def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    prompts = build_prompts(n)
    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(
        connector=conn, timeout=aiohttp.ClientTimeout(total=600)
    ) as s:
        out = {}
        set_echo()
        await asyncio.sleep(1.5)
        tp, prob, _ = await measure(s, prompts)
        out["echo_full_bd8"] = {"tput": tp, "problems": prob}
        print(f"echo_full_bd8      : {tp:7.1f} tok/s  problems={prob}", flush=True)

        for cutoff in (1.35, 1.55, 1.75, 1.95, 2.10):
            set_v2(cutoff)
            await asyncio.sleep(1.5)
            tp, prob, res = await measure(s, prompts)
            out[f"v2_h{cutoff}"] = {"tput": tp, "problems": prob}
            print(
                f"entropy_gate_v2 h={cutoff:<5}: {tp:7.1f} tok/s  problems={prob}",
                flush=True,
            )

        p = os.path.join(ROOT, "results", "entropy_gate_v2_cutoff_sweep.json")
        with open(p, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {p}")


asyncio.run(main())
