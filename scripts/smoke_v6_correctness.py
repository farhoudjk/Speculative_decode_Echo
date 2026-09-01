#!/usr/bin/env python3
"""entropy_gate_v6 correctness smoke test -- same bar as every prior mode
this session: mixed-difficulty concurrent batch at n=16 from the SAME
random.seed(101) HumanEval groups smoke_10random_bins_v4v5.py uses, zero
failures, coherent output, and a temperature=0 determinism check (same
prompt run twice -> byte-identical).
"""
import asyncio
import json
import os
import sys

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
MT = 64
N = 16
TAU = "0:0.725,2:0.124,4:0.011"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6CFG = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
         "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    ALL_PROMPTS = json.load(f)

import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(10)]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_v6():
    _write({**BASE, **V6CFG, "mode": "entropy_gate_v6", "budget_depth": 8,
            "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
            "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v6_exit_window": 8,
            "entropy_gate_bypass_enabled": True})


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt=MT):
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0,
                                                     "max_new_tokens": mt}}) as r:
        if r.status != 200:
            return {"err": f"HTTP {r.status}"}
        obj = await r.json()
    return {"text": obj.get("text", ""),
            "ntok": obj.get("meta_info", {}).get("completion_tokens", 0)}


async def main():
    set_v6()
    await asyncio.sleep(0.5)
    fails = 0
    empties = 0
    total = 0
    per_group = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        # --- pass 1 over all 10 groups, collect outputs ---
        run1 = {}
        for gi, idxs in enumerate(GROUPS):
            prompts = [ALL_PROMPTS[i] for i in idxs]
            await flush(s)
            res = await asyncio.gather(*[one(s, p) for p in prompts],
                                       return_exceptions=True)
            texts = []
            gfail = 0
            for r in res:
                total += 1
                if isinstance(r, Exception) or (isinstance(r, dict) and "err" in r):
                    gfail += 1
                    fails += 1
                    texts.append(None)
                else:
                    if not r["text"].strip() or r["ntok"] == 0:
                        empties += 1
                    texts.append(r["text"])
            run1[gi] = texts
            per_group.append(gfail)
            print(f"group {gi}: fail={gfail} ntok_ok={sum(1 for t in texts if t)}",
                  flush=True)

        # --- determinism: re-run every group, compare byte-for-byte ---
        mismatch = 0
        compared = 0
        for gi, idxs in enumerate(GROUPS):
            prompts = [ALL_PROMPTS[i] for i in idxs]
            await flush(s)
            res = await asyncio.gather(*[one(s, p) for p in prompts],
                                       return_exceptions=True)
            for j, r in enumerate(res):
                if isinstance(r, Exception) or (isinstance(r, dict) and "err" in r):
                    fails += 1
                    continue
                a = run1[gi][j]
                if a is None:
                    continue
                compared += 1
                if a != r["text"]:
                    mismatch += 1
                    if mismatch <= 2:
                        print(f"  MISMATCH g{gi} row{j}\n  A={a[:160]!r}\n  B={r['text'][:160]!r}",
                              flush=True)
            print(f"determinism group {gi}: cumulative mismatch={mismatch}", flush=True)

    # coherence sample
    print("\n--- sample output (group 0, row 0) ---", flush=True)
    print(repr(run1[0][0][:400]), flush=True)

    print(f"\nTOTAL requests={total*2} fails={fails} empty_outputs={empties}")
    print(f"determinism compared={compared} byte_identical={compared - mismatch} mismatches={mismatch}")
    ok = (fails == 0 and empties == 0 and mismatch == 0)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


asyncio.run(main())
