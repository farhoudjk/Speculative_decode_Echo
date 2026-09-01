#!/usr/bin/env python3
"""Quick correctness smoke test for Qwen3-8B + EAGLE3 before running the
full HumanEval/GSM8K/Alpaca sweeps on this model -- confirms each of the 6
arms produces coherent, non-empty, deterministic (temperature=0) output
with zero request failures on a small mixed batch, before trusting any
throughput numbers from it.
"""
import asyncio
import json
import os

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
TAU = "0:0.725,2:0.124,4:0.011"
URL = "http://127.0.0.1:30000/generate"
MT = 48

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    HUMANEVAL = json.load(f)
with open(os.path.join(ROOT, "prompts", "prompts_gsm8k.json")) as f:
    GSM8K = json.load(f)
with open(os.path.join(ROOT, "prompts", "prompts_alpaca.json")) as f:
    ALPACA = json.load(f)

PROMPTS = [HUMANEVAL[0], HUMANEVAL[10], GSM8K[0], GSM8K[10], ALPACA[0], ALPACA[10]]

ARMS = ["echo_full_bd8", "echo_full_bd2", "entropy_gate", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_arm(label):
    if label == "echo_full_bd8":
        _write({**BASE, "mode": "echo_full", "budget_depth": 8})
    elif label == "echo_full_bd2":
        _write({**BASE, "mode": "echo_full", "budget_depth": 2})
    elif label == "entropy_gate":
        _write({**BASE, **V6, "mode": "entropy_gate", "budget_depth": 8,
                "entropy_gate_h_cutoff": 1.35, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v4":
        _write({**BASE, **V6, "mode": "entropy_gate_v4", "budget_depth": 8,
                "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
                "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v5":
        _write({**BASE, **V6, "mode": "entropy_gate_v5", "budget_depth": 8,
                "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
                "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v5_exit_window": 8,
                "entropy_gate_v5_exit_saturation": 0.75, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v6":
        _write({**BASE, **V6, "mode": "entropy_gate_v6", "budget_depth": 8,
                "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
                "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v6_exit_window": 8,
                "entropy_gate_bypass_enabled": True})
    else:
        raise ValueError(label)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    meta = obj.get("meta_info", {})
    return {"text": obj.get("text", ""), "ntok": meta.get("completion_tokens", 0),
            "finish_reason": meta.get("finish_reason")}


async def run_arm(s, label):
    set_arm(label)
    await asyncio.sleep(0.5)
    await flush(s)
    res = await asyncio.gather(*[one(s, p, MT) for p in PROMPTS], return_exceptions=True)

    fails = [r for r in res if isinstance(r, Exception)]
    empties = [i for i, r in enumerate(res) if not isinstance(r, Exception) and r["ntok"] == 0]

    # determinism check: run twice, compare token counts + first 40 chars
    await flush(s)
    res2 = await asyncio.gather(*[one(s, p, MT) for p in PROMPTS], return_exceptions=True)
    mismatches = []
    for i, (r1, r2) in enumerate(zip(res, res2)):
        if isinstance(r1, Exception) or isinstance(r2, Exception):
            continue
        if r1["text"][:80] != r2["text"][:80]:
            mismatches.append(i)

    print(f"\n=== {label} ===")
    print(f"  fails={len(fails)}  empties={empties}  determinism_mismatches={mismatches}")
    for i, r in enumerate(res):
        if isinstance(r, Exception):
            print(f"  [{i}] EXCEPTION: {r}")
        else:
            preview = r["text"][:70].replace("\n", "\\n")
            print(f"  [{i}] ntok={r['ntok']:3d} finish={r['finish_reason']}  text=\"{preview}...\"")

    return {"label": label, "fails": len(fails), "empties": empties, "mismatches": mismatches}


async def main():
    conn = aiohttp.TCPConnector(limit=64)
    all_results = []
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=300)) as s:
        for label in ARMS:
            r = await run_arm(s, label)
            all_results.append(r)

    print("\n\n=== SUMMARY ===")
    ok = True
    for r in all_results:
        status = "OK" if (r["fails"] == 0 and not r["empties"] and not r["mismatches"]) else "PROBLEM"
        if status == "PROBLEM":
            ok = False
        print(f"  {r['label']:20s} {status}  fails={r['fails']} empties={r['empties']} mismatches={r['mismatches']}")
    print(f"\nOVERALL: {'PASS' if ok else 'FAIL -- see PROBLEM rows above'}")


asyncio.run(main())
