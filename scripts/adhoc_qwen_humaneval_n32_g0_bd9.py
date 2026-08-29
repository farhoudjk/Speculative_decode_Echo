#!/usr/bin/env python3
"""Ad-hoc extension of smoke_qwen_humaneval_n32.py: group 0 ONLY, adding a
echo_full_bd9 arm (budget_depth=9) alongside the standard 6 spec arms, to
see how a deeper-than-default static tree compares. Same group construction
(seed=101, NUM_GROUPS=8, N=32) so group 0's prompt set is byte-identical to
the earlier full-sweep run's group 0.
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
MT = 64
N = 32
N_CONCURRENT = 32
NPASS = 3
URL = "http://127.0.0.1:30000/generate"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    ALL_PROMPTS = json.load(f)

import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
NUM_GROUPS = 8
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

ARMS = ["echo_full_bd8", "echo_full_bd9", "echo_full_bd2", "entropy_gate",
        "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_arm(label):
    if label == "echo_full_bd8":
        _write({**BASE, "mode": "echo_full", "budget_depth": 8})
    elif label == "echo_full_bd9":
        _write({**BASE, "mode": "echo_full", "budget_depth": 9})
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
    h_vals = [s["h_mean"] for s in steps if s.get("h_mean") is not None]

    shrunk_flags = [s.get("shrunk") for s in steps if s.get("shrunk") is not None]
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
        "h_mean_min": min(h_vals) if h_vals else None,
        "h_mean_max": max(h_vals) if h_vals else None,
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
        "h_mean_min": min((p["h_mean_min"] for p in passes if p.get("h_mean_min") is not None), default=None),
        "h_mean_max": max((p["h_mean_max"] for p in passes if p.get("h_mean_max") is not None), default=None),
        "n_steps_logged": sum(p["n_steps_logged"] for p in passes),
        "gate_steps": sum(p.get("gate_steps") or 0 for p in passes),
        "shrunk_frac": med("shrunk_frac"),
        "transitions_flags": sum(p["transitions_flags"] for p in passes
                                 if p.get("transitions_flags") is not None) or None,
    }


async def main():
    if not os.path.exists(STEP_LOG_SENTINEL):
        print(f"WARNING: {STEP_LOG_SENTINEL} does not exist -- entropy will not be captured.", flush=True)

    conn = aiohttp.TCPConnector(limit=64)
    idxs = GROUPS[0]
    prompts = [ALL_PROMPTS[i] for i in idxs[:N_CONCURRENT]]
    print(f"=== group 0 (prompt idxs {idxs[:4]}..., using first {N_CONCURRENT}) ===", flush=True)

    results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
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
            results[label] = r
            if "error" in r:
                print(f"  {label:20s} ERROR: {r['error']}", flush=True)
            else:
                h_str = (f"h_avg={r['h_mean_avg']:.3f} (min={r['h_mean_min']:.3f} max={r['h_mean_max']:.3f}, "
                          f"n={r['n_steps_logged']})" if r['h_mean_avg'] is not None else "h=n/a")
                mat_str = f"{r['mat']:.3f}" if r['mat'] is not None else "n/a"
                st = ""
                if r.get("gate_steps"):
                    st = f"  shrunk={r['shrunk_frac']*100:.0f}% trans={r['transitions_flags']}/{r['gate_steps']}steps"
                print(f"  {label:20s} tput={r['throughput']:7.2f} tok/s  e2e_p50={r['e2e_p50']*1000:7.1f}ms  "
                      f"MAT={mat_str}  {h_str}  fail={r['fail']}{st}", flush=True)

    out_path = os.path.join(ROOT, "results", "adhoc_qwen_humaneval_n32_g0_bd9.json")
    with open(out_path, "w") as f:
        json.dump({"group0_idxs": idxs, "results": results}, f, indent=2)
    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
