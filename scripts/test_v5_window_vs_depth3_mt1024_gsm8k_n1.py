#!/usr/bin/env python3
"""One-off comparison at GSM8K, N=1, max_new_tokens=1024 (4x the project's
normal 256 for this dataset, to see if v5's window sensitivity or the
depth-3 baseline's relative standing changes with much longer completions):

  - entropy_gate_v5, exit_window=4
  - entropy_gate_v5, exit_window=8 (default)
  - eagle3_depth3: a REAL physical depth-3 draft tree
    (--speculative-num-steps=3, no BudgetGate at all), same idea as the
    depth-2 baseline in launch_server_llama31_depth2.sh.

The gate arms and the depth3 baseline need DIFFERENT servers (gate arms:
launch_server_llama31.sh; depth3: launch_server_llama31_depth3.sh) so
this script only measures whichever arms match the CURRENTLY RUNNING
server, selected via --arms.

Same seed=101 group construction as the other N=1 GSM8K scripts (10
groups of 16 prompts, first prompt of each group used at N=1).
"""
import argparse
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
NUM_GROUPS = 10
N = 16               # group CONTENT size, matches the project's N<=16 convention
N_CONCURRENT = 1
MT = 1024

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

with open(os.path.join(ROOT, "prompts", "prompts_gsm8k.json")) as f:
    ALL_PROMPTS = json.load(f)

import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

GATE_ARMS = ["entropy_gate_v5_w4", "entropy_gate_v5_w8"]
DEPTH3_ARMS = ["eagle3_depth3"]
ALL_ARMS = GATE_ARMS + DEPTH3_ARMS


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_arm(label):
    if label == "entropy_gate_v5_w4":
        _write({**BASE, **V6, "mode": "entropy_gate_v5", "budget_depth": 8,
                "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
                "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v5_exit_window": 4,
                "entropy_gate_v5_exit_saturation": 0.75, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v5_w8":
        _write({**BASE, **V6, "mode": "entropy_gate_v5", "budget_depth": 8,
                "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
                "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v5_exit_window": 8,
                "entropy_gate_v5_exit_saturation": 0.75, "entropy_gate_bypass_enabled": True})
    elif label == "eagle3_depth3":
        # No BudgetGate involved -- the depth-3 server IS the mechanism
        # (real --speculative-num-steps=3). Use uniform mode so the gate
        # singleton (if present at all on this server) does no gating.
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

    shrunk_flags = [st.get("shrunk") for st in steps if st.get("shrunk") is not None]
    flag_transitions = sum(1 for a, b in zip(shrunk_flags, shrunk_flags[1:]) if a != b)

    return {
        "gate_steps": len(shrunk_flags),
        "shrunk_frac": (sum(1 for f in shrunk_flags if f) / len(shrunk_flags)
                        if shrunk_flags else None),
        "transitions_flags": flag_transitions if shrunk_flags else None,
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
        "gate_steps": sum(p.get("gate_steps") or 0 for p in passes),
        "shrunk_frac": med("shrunk_frac"),
        "transitions_flags": sum(p["transitions_flags"] for p in passes
                                 if p.get("transitions_flags") is not None) or None,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", choices=["gate", "depth3"], required=True,
                        help="'gate' for entropy_gate_v5 w4/w8 (normal spec server), "
                             "'depth3' for eagle3_depth3 (depth-3 server)")
    args = parser.parse_args()
    arms = GATE_ARMS if args.arms == "gate" else DEPTH3_ARMS

    if not os.path.exists(STEP_LOG_SENTINEL):
        print(f"WARNING: {STEP_LOG_SENTINEL} does not exist -- entropy/state will not be captured.", flush=True)

    out_path = os.path.join(ROOT, "results", f"v5_window_vs_depth3_mt1024_gsm8k_n1_{args.arms}.json")
    conn = aiohttp.TCPConnector(limit=64)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for gi, idxs in enumerate(GROUPS):
            prompts = [ALL_PROMPTS[i] for i in idxs[:N_CONCURRENT]]
            print(f"\n=== gsm8k N=1 MT=1024 group {gi} (prompt idx {idxs[0]}) ===", flush=True)
            all_results[gi] = {}
            for label in arms:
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
                    st = ""
                    if r.get("gate_steps"):
                        st = (f"  shrunk={r['shrunk_frac']*100:.0f}% "
                              f"trans={r['transitions_flags']}/{r['gate_steps']}steps")
                    print(f"  {label:20s} tput={r['throughput']:7.2f} tok/s  "
                          f"e2e_p50={r['e2e_p50']*1000:8.1f}ms  MAT={mat_str}  {h_str}  "
                          f"fail={r['fail']}{st}", flush=True)
            with open(out_path, "w") as f:
                json.dump({"groups": GROUPS, "results": all_results}, f, indent=2)

    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
