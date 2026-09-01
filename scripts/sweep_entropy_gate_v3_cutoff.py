"""entropy_gate_v3 cutoff sensitivity probe.

Same methodology and the SAME cutoff values as
sweep_entropy_gate_v2_cutoff.py, so v3's curve is directly comparable to
v2's already-recorded one (results/entropy_gate_v2_cutoff_sweep.json).

What the shape of the curve distinguishes:
  * If v3 is flat-and-low then jumps at the cutoff where the split rate
    hits zero -- same signature as v2 -- the per-row DEMOTION is costing
    more than it saves, just as per-row EXCLUSION did.
  * If v3 instead peaks at an interior cutoff, the split is buying
    something real and the mode has an operating point worth tuning.
"""
import asyncio
import json
import os
import sys
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from smoke_entropy_gate_v2 import build_prompts, coherence_report  # noqa: E402

URL = "http://127.0.0.1:30000/generate"


def set_v3(cutoff, min_kept=1):
    base = {
        "tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05,
        "mode": "entropy_gate_v3", "budget_depth": 8,
        "entropy_gate_h_cutoff": cutoff,
        "entropy_gate_bypass_enabled": True,
        "entropy_gate_v2_min_kept_rows": min_kept,
    }
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_mode(mode, bypass=False):
    base = {
        "tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05,
        "mode": mode, "budget_depth": 8,
    }
    if bypass:
        base["entropy_gate_h_cutoff"] = 1.35
        base["entropy_gate_bypass_enabled"] = True
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt):
    async with s.post(URL, json={
        "text": prompt,
        "sampling_params": {"temperature": 0, "max_new_tokens": MT},
    }) as r:
        if r.status != 200:
            return {"error": f"HTTP {r.status}"}
        return await r.json()


async def measure(s, prompts):
    await flush(s)
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p) for p in prompts])
    wall = time.monotonic() - t0
    toks = sum(o.get("meta_info", {}).get("completion_tokens", 0)
               for o in res if "error" not in o)
    mats = [o.get("meta_info", {}).get("spec_accept_length")
            for o in res if "error" not in o]
    mats = [m for m in mats if m is not None]
    return toks / wall, len(coherence_report(res)), (sum(mats)/len(mats) if mats else None)


async def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    prompts = build_prompts(n)
    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(
        connector=conn, timeout=aiohttp.ClientTimeout(total=600)
    ) as s:
        out = {}

        set_mode("echo_full")
        await asyncio.sleep(1.5)
        tp, prob, mat = await measure(s, prompts)
        out["echo_full_bd8"] = {"tput": tp, "problems": prob, "mat": mat}
        print(f"echo_full_bd8      : {tp:7.1f} tok/s mat={mat} problems={prob}", flush=True)

        set_mode("entropy_gate", bypass=True)
        await asyncio.sleep(1.5)
        tp, prob, mat = await measure(s, prompts)
        out["entropy_gate"] = {"tput": tp, "problems": prob, "mat": mat}
        print(f"entropy_gate h=1.35: {tp:7.1f} tok/s mat={mat} problems={prob}", flush=True)

        for cutoff in (1.35, 1.55, 1.75, 1.95, 2.10):
            set_v3(cutoff)
            await asyncio.sleep(1.5)
            tp, prob, mat = await measure(s, prompts)
            out[f"v3_h{cutoff}"] = {"tput": tp, "problems": prob, "mat": mat}
            print(f"entropy_gate_v3 h={cutoff:<5}: {tp:7.1f} tok/s mat={mat} problems={prob}",
                  flush=True)

        p = os.path.join(ROOT, "results", "entropy_gate_v3_cutoff_sweep.json")
        with open(p, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {p}")


asyncio.run(main())
