#!/usr/bin/env python3
"""Smoke-level test: 10 randomly-sampled groups of 16 real HumanEval
prompts each (random.seed(101), fresh groups distinct from every earlier
group built this session -- 10*16=160 of 256 prompts, still
non-overlapping), at N=16, NPASS=3 (median over 3 passes per cell),
comparing echo_full bd8, entropy_gate, entropy_gate_v4 (depth=2),
entropy_gate_v5 (depth=2), and genuine no-spec decoding.

Captures per-batch entropy (via STEP_TIME_LOG's sentinel-file mechanism,
averaging h_mean across all decode steps of a measurement, taking the
MEDIAN pass's own logged steps for consistency) alongside tput, e2e p50,
and MAT for each arm on each group.

no-spec requires a SEPARATE server (launch_server_llama31_nospec.sh, no
draft model loaded at all) -- this script only measures whichever arms
match the CURRENTLY RUNNING server. Run once against the normal
speculative server (default), then again with --nospec against the
no-spec server.
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
STEP_LOG_PATH = "/home/ubuntu/sglang_work/step_time_log.jsonl"
STEP_LOG_SENTINEL = "/home/ubuntu/sglang_work/step_time_log.enable"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 64
N = 16
NPASS = 3
URL = "http://127.0.0.1:30000/generate"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    ALL_PROMPTS = json.load(f)

# 10 fresh random groups, seed=101, distinct from every earlier group this session.
import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
NUM_GROUPS = 10
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

SPEC_ARMS = ["echo_full_bd8", "entropy_gate", "entropy_gate_v4", "entropy_gate_v5"]
NOSPEC_ARMS = ["nospec"]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_arm(label):
    if label == "echo_full_bd8":
        _write({**BASE, "mode": "echo_full", "budget_depth": 8})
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
    else:
        raise ValueError(label)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "e2e": meta.get("e2e_latency"),
            "ntok": meta.get("completion_tokens", 0), "verify": meta.get("spec_verify_ct", 0)}


def line_count():
    if not os.path.exists(STEP_LOG_PATH):
        return 0
    with open(STEP_LOG_PATH) as f:
        return sum(1 for _ in f)


def read_lines_from(start_line):
    if not os.path.exists(STEP_LOG_PATH):
        return []
    with open(STEP_LOG_PATH) as f:
        lines = f.readlines()[start_line:]
    out = []
    for l in lines:
        if not l.strip():
            continue
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            continue
    return out


async def one_pass(s, label, prompts, is_nospec, warm):
    if not is_nospec and not warm:
        set_arm(label)
        await asyncio.sleep(0.5)
    await flush(s)
    start_line = line_count()
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, MT) for p in prompts], return_exceptions=True)
    wall = time.monotonic() - t0
    steps = read_lines_from(start_line)

    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return {"error": "all requests failed", "fail": fail}

    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    h_vals = [s["h_mean"] for s in steps if s.get("h_mean") is not None]

    return {
        "fail": fail,
        "throughput": tot / wall,
        "mat": (tot / ver) if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "h_mean_avg": statistics.mean(h_vals) if h_vals else None,
        "h_mean_min": min(h_vals) if h_vals else None,
        "h_mean_max": max(h_vals) if h_vals else None,
        "n_steps_logged": len(steps),
    }


async def measure(s, label, prompts, is_nospec):
    if not is_nospec:
        set_arm(label)
        await asyncio.sleep(0.5)
    await flush(s)
    # discarded warmup
    _ = await asyncio.gather(*[one(s, p, min(24, MT)) for p in prompts], return_exceptions=True)
    await flush(s)

    passes = []
    for p_idx in range(NPASS):
        r = await one_pass(s, label, prompts, is_nospec, warm=True)
        if "error" in r:
            return r
        passes.append(r)

    def med(key):
        vals = [p[key] for p in passes if p.get(key) is not None]
        return statistics.median(vals) if vals else None

    return {
        "fail": sum(p["fail"] for p in passes),
        "throughput": med("throughput"),
        "mat": med("mat"),
        "e2e_p50": med("e2e_p50"),
        "h_mean_avg": med("h_mean_avg"),
        "h_mean_min": min((p["h_mean_min"] for p in passes if p.get("h_mean_min") is not None), default=None),
        "h_mean_max": max((p["h_mean_max"] for p in passes if p.get("h_mean_max") is not None), default=None),
        "n_steps_logged": sum(p["n_steps_logged"] for p in passes),
        "passes": passes,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nospec", action="store_true")
    args = parser.parse_args()
    is_nospec = args.nospec
    arms = NOSPEC_ARMS if is_nospec else SPEC_ARMS

    if not is_nospec and not os.path.exists(STEP_LOG_SENTINEL):
        print(f"WARNING: {STEP_LOG_SENTINEL} does not exist -- entropy will not be captured.", flush=True)

    conn = aiohttp.TCPConnector(limit=64)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for gi, idxs in enumerate(GROUPS):
            prompts = [ALL_PROMPTS[i] for i in idxs]
            print(f"\n=== group {gi} (prompt idxs {idxs[:4]}...) ===", flush=True)
            all_results[gi] = {}
            for label in arms:
                r = await measure(s, label, prompts, is_nospec)
                r.pop("passes", None)
                all_results[gi][label] = r
                if "error" in r:
                    print(f"  {label:20s} ERROR: {r['error']}", flush=True)
                else:
                    h_str = (f"h_avg={r['h_mean_avg']:.3f} (min={r['h_mean_min']:.3f} max={r['h_mean_max']:.3f}, "
                              f"n={r['n_steps_logged']})" if r['h_mean_avg'] is not None else "h=n/a")
                    mat_str = f"{r['mat']:.3f}" if r['mat'] is not None else "n/a"
                    print(f"  {label:20s} tput={r['throughput']:7.2f} tok/s  e2e_p50={r['e2e_p50']*1000:7.1f}ms  "
                          f"MAT={mat_str}  {h_str}  fail={r['fail']}", flush=True)

    suffix = "nospec" if is_nospec else "spec"
    out_path = os.path.join(ROOT, "results", f"10randombins_v4v5_{suffix}.json")
    with open(out_path, "w") as f:
        json.dump({"groups": GROUPS, "results": all_results}, f, indent=2)
    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
