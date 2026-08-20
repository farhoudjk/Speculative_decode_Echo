#!/usr/bin/env python3
"""Regime diagnostic: characterize compute-bound vs memory-bound vs KV-pressure
operating points across the (n, rate) grid, independent of arm comparison.

Motivation: budget_depth=4 is a single static constant used at every batch
size and arrival rate (see mvss_ext/sglang_budget_gate.py). Whether that's
the right amount of speculative depth to "afford" depends on how much spare
compute/memory-bandwidth/KV-cache headroom the server actually has at a given
(n, rate) -- which is exactly the thing this script measures, so a dynamic
budget rule (step 2) can be grounded in a measured regime boundary instead of
a guessed formula.

Samples three signals concurrently while each sweep cell runs:
  - SM utilization (`nvidia-smi --query-gpu=utilization.gpu`) -- compute-bound
    indicator. High + saturated across the cell duration = compute-bound.
  - Memory-controller utilization (`utilization.memory`) -- bandwidth-bound
    indicator, distinct from `memory.used` (capacity). High relative to SM%
    = memory-bandwidth-bound rather than compute-bound.
  - KV cache occupancy (`sglang:token_usage` gauge from the server's
    Prometheus /metrics endpoint, enabled via --enable-metrics) -- how close
    the pool is to eviction/preemption pressure.

Runs ONE arm only (echo_full by default -- the baseline, so the regime map
isn't itself a confound when later comparing arms against it) across the
existing n x rate grid, single pass per cell (this is a regime characterization
sweep, not a throughput comparison -- doesn't need NPASS medians).

Requires:
  - Server launched with --enable-metrics (see launch_server.sh; add the flag
    if not already present).
  - nvidia-smi on PATH.

Usage: python3 scripts/regime_diag.py [--ns 32,64,128,256] [--rates 4,8,16]
                                       [--arm echo_full] [--mt 256]
"""
import argparse
import asyncio
import json
import os
import re
import statistics
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
BASE_URL = "http://127.0.0.1:30000"
GEN_URL = f"{BASE_URL}/generate"
METRICS_URL = f"{BASE_URL}/metrics"
TAU = "0:0.725,2:0.124,4:0.011"
SAMPLE_INTERVAL_S = 0.5

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)

_TOKEN_USAGE_RE = re.compile(r'^sglang:token_usage(?:\{[^}]*\})?\s+([0-9.eE+-]+)', re.M)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "priced_v2":
        base["mode"] = "priced_v2"
        base["revival_scale"] = 0.20
        base["revival_frac"] = 0.5
    elif label == "echo_full":
        base["mode"] = "echo_full"
    else:
        base["mode"] = label
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post(f"{BASE_URL}/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt, delay):
    if delay > 0:
        await asyncio.sleep(delay)
    t0 = time.monotonic()
    async with s.post(GEN_URL, json={"text": prompt,
                                     "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {
        "wall": wall,
        "ntok": meta.get("completion_tokens", 0),
        "verify": meta.get("spec_verify_ct", 0),
    }


def read_nvidia_smi():
    """Single-shot SM% / mem-controller% / mem-used sample. Blocking subprocess
    call (~20-50ms) -- run via to_thread from the async sampler so it doesn't
    stall the event loop driving request dispatch."""
    import subprocess
    out = subprocess.run(
        ["nvidia-smi",
         "--query-gpu=utilization.gpu,utilization.memory,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5,
    ).stdout.strip()
    sm, mem_ctrl, mem_used = (float(x) for x in out.split(","))
    return sm, mem_ctrl, mem_used


async def read_token_usage(s):
    try:
        async with s.get(METRICS_URL) as r:
            text = await r.text()
        m = _TOKEN_USAGE_RE.search(text)
        return float(m.group(1)) if m else None
    except Exception:
        return None


async def sample_loop(s, samples, stop_event):
    while not stop_event.is_set():
        sm, mem_ctrl, mem_used = await asyncio.to_thread(read_nvidia_smi)
        token_usage = await read_token_usage(s)
        samples.append({
            "t": time.monotonic(),
            "sm_pct": sm,
            "mem_ctrl_pct": mem_ctrl,
            "mem_used_mib": mem_used,
            "token_usage": token_usage,
        })
        await asyncio.sleep(SAMPLE_INTERVAL_S)


def summarize_samples(samples):
    if not samples:
        return {}
    sm = [s["sm_pct"] for s in samples]
    mc = [s["mem_ctrl_pct"] for s in samples]
    mu = [s["mem_used_mib"] for s in samples]
    tu = [s["token_usage"] for s in samples if s["token_usage"] is not None]
    out = {
        "n_samples": len(samples),
        "sm_pct_mean": statistics.mean(sm),
        "sm_pct_p95": sorted(sm)[int(len(sm) * 0.95)] if len(sm) > 1 else sm[0],
        "mem_ctrl_pct_mean": statistics.mean(mc),
        "mem_ctrl_pct_p95": sorted(mc)[int(len(mc) * 0.95)] if len(mc) > 1 else mc[0],
        "mem_used_mib_mean": statistics.mean(mu),
        "mem_used_mib_max": max(mu),
    }
    if tu:
        out["token_usage_mean"] = statistics.mean(tu)
        out["token_usage_max"] = max(tu)
    else:
        out["token_usage_mean"] = None
        out["token_usage_max"] = None
    return out


async def run_cell(s, n, rate, mt, seed):
    rng = __import__("random").Random(seed)
    delays, t = [], 0.0
    for _ in range(n):
        delays.append(t)
        if rate:
            t += rng.expovariate(rate)
    prompts = [POOL[i % len(POOL)] for i in range(n)]

    samples = []
    stop_event = asyncio.Event()
    sampler = asyncio.create_task(sample_loop(s, samples, stop_event))

    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt, d) for p, d in zip(prompts, delays)],
                               return_exceptions=True)
    wall = time.monotonic() - t0

    stop_event.set()
    await sampler

    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    regime = summarize_samples(samples)
    return {
        "fail": fail, "wall": wall, "n_ok": len(ok),
        "throughput": tot / wall,
        "mat": tot / ver if ver else None,
        **regime,
    }


async def measure(s, label, n, rate, mt, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, max(4, n // 4), rate, min(24, mt), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, n, rate, mt, seed)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="32,64,128,256")
    ap.add_argument("--rates", default="4,8,16")
    ap.add_argument("--arm", default="echo_full")
    ap.add_argument("--mt", type=int, default=256)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results", "regime_diag.json"))
    args = ap.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    rates = [int(x) for x in args.rates.split(",")]

    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        tu = await read_token_usage(s)
        if tu is None:
            print("[WARN] sglang:token_usage not found at /metrics -- is the "
                  "server launched with --enable-metrics? KV occupancy will "
                  "be recorded as null for every cell.")

        set_arm(args.arm); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        results = {}
        for n in ns:
            for rate in rates:
                seed = n * 13 + rate * 977 + 7
                r = await measure(s, args.arm, n, rate, args.mt, seed=seed)
                results[(n, rate)] = r
                if r:
                    print(f"[n={n:4d} rate={rate:2d}] tput={r['throughput']:7.2f} "
                          f"mat={r['mat']:.3f} "
                          f"sm%={r['sm_pct_mean']:5.1f} (p95={r['sm_pct_p95']:5.1f}) "
                          f"memctrl%={r['mem_ctrl_pct_mean']:5.1f} (p95={r['mem_ctrl_pct_p95']:5.1f}) "
                          f"kv_usage={r['token_usage_mean']!s:>6} (max={r['token_usage_max']!s}) "
                          f"fail={r['fail']}")
                else:
                    print(f"[n={n:4d} rate={rate:2d}] FAILED")

        out = {
            "arm": args.arm, "mt": args.mt,
            "cells": [
                {"n": n, "rate": rate, **(r or {"failed": True})}
                for (n, rate), r in results.items()
            ],
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\nWrote {args.out}")

        print("\n=== REGIME SUMMARY ===")
        print(f"{'n':>5} {'rate':>5} {'tput':>8} {'sm%':>6} {'memctrl%':>9} {'kv_usage':>9}  regime")
        for n in ns:
            for rate in rates:
                r = results.get((n, rate))
                if not r:
                    continue
                sm = r["sm_pct_mean"]
                mc = r["mem_ctrl_pct_mean"]
                tu = r["token_usage_mean"]
                if sm >= 80:
                    regime = "compute-bound"
                elif mc > sm + 10:
                    regime = "memory-bandwidth-bound"
                else:
                    regime = "under-utilized / slack"
                if tu is not None and tu >= 0.85:
                    regime += " + KV-pressure"
                tu_s = f"{tu:.3f}" if tu is not None else "n/a"
                print(f"{n:5d} {rate:5d} {r['throughput']:8.2f} {sm:6.1f} {mc:9.1f} {tu_s:>9}  {regime}")


asyncio.run(main())
