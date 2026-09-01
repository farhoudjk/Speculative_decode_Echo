#!/usr/bin/env python3
"""Sanity check: confirm echo_full_bd8 and eagle3_depth8 (uniform mode)
genuinely DIVERGE once batch size exceeds min_active (default 1) --
at N=1, select() early-exits via `if n <= self.min_active: return
torch.ones(n)` BEFORE the mode dispatch ever runs, so echo_full's
tau-threshold+revival logic and uniform's no-op are provably identical at
N=1 by construction, not because the fix is broken. This should stop
being true at N=4 (n=4 > min_active=1), where echo_full's real Phase-1
cuts + capped Phase-2 revival should produce a MEASURABLE MAT/utilization
difference from a pure no-op depth-8 tree.

HumanEval only, N=4, 5 groups x 3 passes (same convention as the paper
experiment). Run against the normal Llama spec server
(launch_server_llama31.sh) -- both arms use the SAME server (echo_full_bd8
via mode=echo_full, eagle3_depth8 via mode=uniform), no server swap needed.
"""
import asyncio
import json
import os
import statistics
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
STEP_LOG_PATH = "/home/ubuntu/sglang_work/step_time_log.jsonl"
STEP_LOG_SENTINEL = "/home/ubuntu/sglang_work/step_time_log.enable"
TAU = "0:0.725,2:0.124,4:0.011"
URL = "http://127.0.0.1:30000/generate"
NPASS = 3
NUM_GROUPS = 5
N = 16
N_CONCURRENT = 4
MT = 1024

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    ALL_PROMPTS = json.load(f)

import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

ARMS = ["echo_full_bd8", "eagle3_depth8"]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_arm(label):
    if label == "echo_full_bd8":
        _write({**BASE, "mode": "echo_full", "budget_depth": 8})
    elif label == "eagle3_depth8":
        _write({**BASE, "mode": "uniform", "budget_depth": 8})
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


async def one_pass(s, label, prompts, warm):
    if not warm:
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
    h_vals = [st["h_mean"] for st in steps if st.get("h_mean") is not None]

    return {
        "fail": fail,
        "throughput": tot / wall,
        "mat": (tot / ver) if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "h_mean_avg": statistics.mean(h_vals) if h_vals else None,
        "n_steps_logged": len(steps),
    }


async def measure(s, label, prompts):
    set_arm(label)
    await asyncio.sleep(0.5)
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, MT)) for p in prompts], return_exceptions=True)
    await flush(s)

    passes = []
    for p_idx in range(NPASS):
        r = await one_pass(s, label, prompts, warm=True)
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
        "n_steps_logged": sum(p["n_steps_logged"] for p in passes),
    }


async def main():
    if not os.path.exists(STEP_LOG_SENTINEL):
        print(f"WARNING: {STEP_LOG_SENTINEL} does not exist -- entropy will not be captured.", flush=True)

    out_path = os.path.join(ROOT, "results", "sanity_check_min_active_n4_humaneval.json")
    conn = aiohttp.TCPConnector(limit=64)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for gi, idxs in enumerate(GROUPS):
            prompts = [ALL_PROMPTS[i] for i in idxs[:N_CONCURRENT]]
            print(f"\n=== humaneval N=4 MT=1024 group {gi} (idxs {idxs[:4]}) ===", flush=True)
            all_results[gi] = {}
            for label in ARMS:
                for attempt in range(3):
                    try:
                        r = await measure(s, label, prompts)
                        break
                    except aiohttp.ClientConnectionError as e:
                        print(f"  {label:20s} connection error (attempt {attempt+1}/3): {e} -- retrying", flush=True)
                        await asyncio.sleep(5.0)
                else:
                    r = {"error": "server disconnected after 3 retries"}
                all_results[gi][label] = r
                if "error" in r:
                    print(f"  {label:20s} ERROR: {r['error']}", flush=True)
                else:
                    h_str = (f"h_avg={r['h_mean_avg']:.3f}" if r['h_mean_avg'] is not None else "h=n/a")
                    mat_str = f"{r['mat']:.3f}" if r['mat'] is not None else "n/a"
                    print(f"  {label:20s} tput={r['throughput']:7.2f} tok/s  "
                          f"e2e_p50={r['e2e_p50']*1000:8.1f}ms  MAT={mat_str}  {h_str}  "
                          f"fail={r['fail']}", flush=True)
            with open(out_path, "w") as f:
                json.dump({"groups": GROUPS, "results": all_results}, f, indent=2)

    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
