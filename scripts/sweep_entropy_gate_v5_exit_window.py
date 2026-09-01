#!/usr/bin/env python3
"""Sensitivity sweep on entropy_gate_v5_exit_window (default 8): tests
window sizes 4, 6, 8, 10 -- everything else about v5 (entry threshold,
exit saturation, shrunk depth) held at its normal default -- to see how
sensitive v5's near-permanent-latch behavior and throughput are to this
one hyperparameter.

Llama-3.1-8B + EAGLE3, HumanEval/GSM8K/Alpaca, N=1 and N=8. Reuses the
exact same seed=101 group construction as the other smoke_10random_bins_*
scripts (same 10 groups of 16 prompts, first N_CONCURRENT fired per cell)
so results are directly comparable to the main v4/v5/v6 study.

Only entropy_gate_v5 is measured here (not the other arms) -- this is a
targeted ablation on one hyperparameter, not a full arm comparison.

Run against the normal speculative server (launch_server_llama31.sh).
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
URL = "http://127.0.0.1:30000/generate"
NPASS = 3
NUM_GROUPS = 10
N = 16  # group CONTENT size -- matches the main study's group construction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

WINDOWS = [4, 6, 8, 10]
DATASETS = {
    "humaneval": {"file": "prompts_humaneval.json", "mt": 64},
    "gsm8k": {"file": "prompts_gsm8k.json", "mt": 256},
    "alpaca": {"file": "prompts_alpaca.json", "mt": 256},
}
BATCH_SIZES = [1, 8]


def make_groups(all_prompts):
    import random as _random
    _rng = _random.Random(101)
    _pool = list(range(len(all_prompts)))
    _rng.shuffle(_pool)
    return [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_v5(window):
    _write({**BASE, **V6, "mode": "entropy_gate_v5", "budget_depth": 8,
            "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
            "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v5_exit_window": window,
            "entropy_gate_v5_exit_saturation": 0.75, "entropy_gate_bypass_enabled": True})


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


async def one_pass(s, window, prompts, mt, warm):
    if not warm:
        set_v5(window)
        await asyncio.sleep(0.5)
    await flush(s)
    start_line = line_count()
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt) for p in prompts], return_exceptions=True)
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

    shrunk_flags = [st.get("shrunk") for st in steps if st.get("shrunk") is not None]
    sw_vals = [st["switches"] for st in steps if st.get("switches") is not None]
    flag_transitions = sum(1 for a, b in zip(shrunk_flags, shrunk_flags[1:]) if a != b)

    return {
        "gate_steps": len(shrunk_flags),
        "shrunk_frac": (sum(1 for f in shrunk_flags if f) / len(shrunk_flags)
                        if shrunk_flags else None),
        "transitions_counter": ((sw_vals[-1] - sw_vals[0]) if len(sw_vals) >= 2 else
                                (0 if sw_vals else None)),
        "transitions_flags": flag_transitions if shrunk_flags else None,
        "fail": fail,
        "throughput": tot / wall,
        "mat": (tot / ver) if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "h_mean_avg": statistics.mean(h_vals) if h_vals else None,
        "h_mean_min": min(h_vals) if h_vals else None,
        "h_mean_max": max(h_vals) if h_vals else None,
        "n_steps_logged": len(steps),
    }


async def measure(s, window, prompts, mt):
    set_v5(window)
    await asyncio.sleep(0.5)
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, mt)) for p in prompts], return_exceptions=True)
    await flush(s)

    passes = []
    for p_idx in range(NPASS):
        r = await one_pass(s, window, prompts, mt, warm=True)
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
    }


async def run_dataset_n(s, dataset_name, n_concurrent, all_results):
    cfg = DATASETS[dataset_name]
    with open(os.path.join(ROOT, "prompts", cfg["file"])) as f:
        all_prompts = json.load(f)
    groups = make_groups(all_prompts)
    mt = cfg["mt"]

    key = f"{dataset_name}_n{n_concurrent}"
    all_results[key] = {}
    for gi, idxs in enumerate(groups):
        prompts = [all_prompts[i] for i in idxs[:n_concurrent]]
        print(f"\n=== {dataset_name} N={n_concurrent} group {gi} (prompt idxs {idxs[:4]}...) ===", flush=True)
        all_results[key][gi] = {}
        for window in WINDOWS:
            for attempt in range(3):
                try:
                    r = await measure(s, window, prompts, mt)
                    break
                except aiohttp.ClientConnectionError as e:
                    print(f"  window={window:2d} connection error (attempt {attempt+1}/3): {e} -- retrying", flush=True)
                    await asyncio.sleep(5.0)
            else:
                r = {"error": "server disconnected after 3 retries"}
            all_results[key][gi][f"window{window}"] = r
            if "error" in r:
                print(f"  window={window:2d}  ERROR: {r['error']}", flush=True)
            else:
                h_str = (f"h_avg={r['h_mean_avg']:.3f}" if r['h_mean_avg'] is not None else "h=n/a")
                mat_str = f"{r['mat']:.3f}" if r['mat'] is not None else "n/a"
                st = ""
                if r.get("gate_steps"):
                    st = (f"  shrunk={r['shrunk_frac']*100:.0f}% "
                          f"trans={r['transitions_flags']}/{r['gate_steps']}steps")
                print(f"  window={window:2d}  tput={r['throughput']:7.2f} tok/s  "
                      f"e2e_p50={r['e2e_p50']*1000:7.1f}ms  MAT={mat_str}  {h_str}  "
                      f"fail={r['fail']}{st}", flush=True)
        # incremental save after each group -- a later crash keeps completed groups
        out_path = os.path.join(ROOT, "results", "entropy_gate_v5_exit_window_sensitivity.json")
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)


async def main():
    if not os.path.exists(STEP_LOG_SENTINEL):
        print(f"WARNING: {STEP_LOG_SENTINEL} does not exist -- entropy/state will not be captured.", flush=True)

    conn = aiohttp.TCPConnector(limit=64)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for dataset_name in ["humaneval", "gsm8k", "alpaca"]:
            for n_concurrent in BATCH_SIZES:
                await run_dataset_n(s, dataset_name, n_concurrent, all_results)

    out_path = os.path.join(ROOT, "results", "entropy_gate_v5_exit_window_sensitivity.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
