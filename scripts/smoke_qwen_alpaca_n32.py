#!/usr/bin/env python3
"""Alpaca dataset, N=32 concurrent, fresh groups (see smoke_10random_bins_v6_n32.py for the HumanEval counterpart) -- 32 > the 16-prompt group
size used at N=1/4/8/16, so this uses FRESH 8 groups of 32 distinct
HumanEval prompts (same random.seed(101) pool/shuffle methodology, group
boundaries just computed at size 20 instead of 16). Group CONTENT is NOT
byte-identical to the smaller-N groups (the first 16 prompts of an N=32
group won't exactly match the corresponding N=16 group), by explicit user
choice, since padding/reusing prompts to reach 32 was rejected as more
artificial than a fresh same-seed draw.

NPASS=3 (median over 3 passes per cell), comparing echo_full bd8,
echo_full bd2, entropy_gate, entropy_gate_v4 (depth=2), entropy_gate_v5
(depth=2), entropy_gate_v6 (depth=2, window=8), and genuine no-spec
decoding.

Also counts REAL shrunk<->full state transitions per arm from
STEP_TIME_LOG's `switches`/`shrunk` fields -- the central measurement for
v6, since v5 proved throughput alone cannot distinguish a working
hysteresis gate from a one-way latch.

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
MT = 256  # Alpaca instruction-following answers run longer than HumanEval completions
N = 32  # group CONTENT size -- fresh groups sized for N=32 concurrency (> the 16-prompt groups used at N<=16)
N_CONCURRENT = 32  # actual concurrent requests fired per measurement cell
NPASS = 3
URL = "http://127.0.0.1:30000/generate"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

with open(os.path.join(ROOT, "prompts", "prompts_alpaca.json")) as f:
    ALL_PROMPTS = json.load(f)

# 8 fresh random groups, seed=101, distinct from every earlier group this session.
import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
NUM_GROUPS = 8  # 256 prompts / 32 per group = 8 non-overlapping groups (fewer than the 10 used at smaller N)
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

SPEC_ARMS = ["echo_full_bd8", "echo_full_bd2", "entropy_gate", "entropy_gate_v4", "entropy_gate_v5",
             "entropy_gate_v6"]
NOSPEC_ARMS = ["nospec"]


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
    # At N=32, flush_cache can 400 ("pending requests") for a SUSTAINED
    # period (observed 20+ seconds in server logs) while previous requests
    # drain -- a short retry budget silently gave up and let the next
    # measurement start while stale requests were still running under the
    # OLD arm's mode (confirmed via server log: #running-req staying > 0,
    # even briefly exceeding N_CONCURRENT, for 20+ seconds). Wait much
    # longer and log if it's taking unusually long, rather than assume a
    # fixed short budget covers it.
    for attempt in range(60):
        async with s.post("http://127.0.0.1:30000/flush_cache") as r:
            ok = r.status == 200
            await r.text()
        if ok:
            break
        if attempt == 9:
            print(f"  [flush] still waiting for pending requests to drain after 10s...", flush=True)
        await asyncio.sleep(2.0)
    else:
        print(f"  [flush] WARNING: flush_cache never returned 200 after 120s -- proceeding anyway", flush=True)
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

    # --- state-machine accounting (v4/v5/v6 only; None elsewhere) -------
    # `shrunk` is per-step bool; `switches` is the worker's CUMULATIVE
    # counter, so transitions inside THIS measurement window = last - first
    # (guarding against the counter not being present for non-gate arms).
    shrunk_flags = [s.get("shrunk") for s in steps if s.get("shrunk") is not None]
    sw_vals = [s["switches"] for s in steps if s.get("switches") is not None]
    # Count transitions directly from the per-step flag sequence too, as an
    # independent check on the cumulative counter.
    flag_transitions = sum(1 for a, b in zip(shrunk_flags, shrunk_flags[1:]) if a != b)
    v6_win_avgs = [s["v6_window_avg"] for s in steps
                   if s.get("v6_window_avg") is not None]

    return {
        "gate_steps": len(shrunk_flags),
        "shrunk_frac": (sum(1 for f in shrunk_flags if f) / len(shrunk_flags)
                        if shrunk_flags else None),
        "transitions_counter": ((sw_vals[-1] - sw_vals[0]) if len(sw_vals) >= 2 else
                                (0 if sw_vals else None)),
        "transitions_flags": flag_transitions if shrunk_flags else None,
        "v6_window_avg_mean": (statistics.mean(v6_win_avgs) if v6_win_avgs else None),
        "v6_window_avg_min": (min(v6_win_avgs) if v6_win_avgs else None),
        "v6_window_avg_max": (max(v6_win_avgs) if v6_win_avgs else None),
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
        "gate_steps": sum(p.get("gate_steps") or 0 for p in passes),
        "shrunk_frac": med("shrunk_frac"),
        "transitions_counter": sum(p["transitions_counter"] for p in passes
                                   if p.get("transitions_counter") is not None) or None,
        "transitions_flags": sum(p["transitions_flags"] for p in passes
                                 if p.get("transitions_flags") is not None) or None,
        "v6_window_avg_mean": med("v6_window_avg_mean"),
        "v6_window_avg_min": min((p["v6_window_avg_min"] for p in passes
                                  if p.get("v6_window_avg_min") is not None), default=None),
        "v6_window_avg_max": max((p["v6_window_avg_max"] for p in passes
                                  if p.get("v6_window_avg_max") is not None), default=None),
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
            # Fresh 20-prompt groups (see module docstring); all 20 are
            # fired concurrently, so N_CONCURRENT == N here (no sub-slice).
            prompts = [ALL_PROMPTS[i] for i in idxs[:N_CONCURRENT]]
            print(f"\n=== group {gi} (prompt idxs {idxs[:4]}..., using first {N_CONCURRENT}) ===", flush=True)
            all_results[gi] = {}
            for label in arms:
                for attempt in range(3):
                    try:
                        r = await measure(s, label, prompts, is_nospec)
                        break
                    except aiohttp.ClientConnectionError as e:
                        print(f"  {label:20s} connection error (attempt {attempt+1}/3): {e} -- retrying after reconnect pause", flush=True)
                        await asyncio.sleep(5.0)
                else:
                    r = {"error": "server disconnected after 3 retries"}
                r.pop("passes", None)
                all_results[gi][label] = r
                if "error" in r:
                    print(f"  {label:20s} ERROR: {r['error']}", flush=True)
                else:
                    h_str = (f"h_avg={r['h_mean_avg']:.3f} (min={r['h_mean_min']:.3f} max={r['h_mean_max']:.3f}, "
                              f"n={r['n_steps_logged']})" if r['h_mean_avg'] is not None else "h=n/a")
                    mat_str = f"{r['mat']:.3f}" if r['mat'] is not None else "n/a"
                    st = ""
                    if r.get("gate_steps"):
                        st = (f"  shrunk={r['shrunk_frac']*100:.0f}% "
                              f"trans={r['transitions_flags']}/{r['gate_steps']}steps")
                        if r.get("v6_window_avg_mean") is not None:
                            st += (f" winavg[min={r['v6_window_avg_min']:.3f} "
                                   f"mean={r['v6_window_avg_mean']:.3f} "
                                   f"max={r['v6_window_avg_max']:.3f}]")
                    print(f"  {label:20s} tput={r['throughput']:7.2f} tok/s  e2e_p50={r['e2e_p50']*1000:7.1f}ms  "
                          f"MAT={mat_str}  {h_str}  fail={r['fail']}{st}", flush=True)

            # incremental save after each group -- a later crash keeps completed groups
            suffix_partial = "nospec" if is_nospec else "spec"
            partial_path = os.path.join(ROOT, "results", f"10randombins_qwen_alpaca_n32_{suffix_partial}.json")
            with open(partial_path, "w") as pf:
                json.dump({"groups": GROUPS, "results": all_results}, pf, indent=2)

    suffix = "nospec" if is_nospec else "spec"
    out_path = os.path.join(ROOT, "results", f"10randombins_qwen_alpaca_n32_{suffix}.json")
    with open(out_path, "w") as f:
        json.dump({"groups": GROUPS, "results": all_results}, f, indent=2)
    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
