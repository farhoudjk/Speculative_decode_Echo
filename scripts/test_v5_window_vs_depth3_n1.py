#!/usr/bin/env python3
"""Generalized version of test_v5_window_vs_depth3_mt1024_gsm8k_n1.py --
parameterized by --dataset and --mt so the same v5-window-vs-depth3
comparison can be run on any dataset at any max_new_tokens, at N=1.

Compares:
  - entropy_gate_v5, exit_window=4
  - entropy_gate_v5, exit_window=8 (default)
  - eagle3_depth3: a REAL physical depth-3 draft tree
    (--speculative-num-steps=3, no BudgetGate at all)

The gate arms and the depth3 baseline need DIFFERENT servers (gate arms:
launch_server_llama31.sh; depth3: launch_server_llama31_depth3.sh) so
this script only measures whichever arms match the CURRENTLY RUNNING
server, selected via --arms.

Same seed=101 group construction as the other N<=16 smoke scripts (10
groups of 16 prompts, first N_CONCURRENT of each group used).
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

DATASET_FILES = {
    "gsm8k": "prompts_gsm8k.json",
    "humaneval": "prompts_humaneval.json",
    "alpaca": "prompts_alpaca.json",
}

GATE_ARMS = ["entropy_gate_v5_w4", "entropy_gate_v5_w8"]
DEPTH3_ARMS = ["eagle3_depth3"]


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


async def one_pass(s, label, prompts, mt, warm):
    if not warm:
        set_arm(label)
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


async def measure(s, label, prompts, mt):
    set_arm(label)
    await asyncio.sleep(0.5)
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, mt)) for p in prompts], return_exceptions=True)
    await flush(s)

    passes = []
    for p_idx in range(NPASS):
        r = await one_pass(s, label, prompts, mt, warm=True)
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
    parser.add_argument("--window", type=int, choices=[4, 8], default=None,
                        help="restrict --arms gate to just one window size (default: both w4 and w8)")
    parser.add_argument("--dataset", choices=list(DATASET_FILES.keys()), required=True)
    parser.add_argument("--mt", type=int, required=True)
    args = parser.parse_args()
    if args.arms == "gate":
        arms = [f"entropy_gate_v5_w{args.window}"] if args.window else GATE_ARMS
    else:
        arms = DEPTH3_ARMS

    with open(os.path.join(ROOT, "prompts", DATASET_FILES[args.dataset])) as f:
        all_prompts = json.load(f)

    import random as _random
    _rng = _random.Random(101)
    _pool = list(range(len(all_prompts)))
    _rng.shuffle(_pool)
    groups = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

    if not os.path.exists(STEP_LOG_SENTINEL):
        print(f"WARNING: {STEP_LOG_SENTINEL} does not exist -- entropy/state will not be captured.", flush=True)

    arms_suffix = args.arms if not (args.arms == "gate" and args.window) else f"gate_w{args.window}"
    out_path = os.path.join(ROOT, "results",
                             f"v5_window_vs_depth3_mt{args.mt}_{args.dataset}_n1_{arms_suffix}.json")
    conn = aiohttp.TCPConnector(limit=64)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for gi, idxs in enumerate(groups):
            prompts = [all_prompts[i] for i in idxs[:N_CONCURRENT]]
            print(f"\n=== {args.dataset} N=1 MT={args.mt} group {gi} (prompt idx {idxs[0]}) ===", flush=True)
            all_results[gi] = {}
            for label in arms:
                for attempt in range(3):
                    try:
                        r = await measure(s, label, prompts, args.mt)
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
                json.dump({"groups": groups, "results": all_results}, f, indent=2)

    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
