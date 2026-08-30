#!/usr/bin/env python3
"""Llama-3.3-70B-Instruct, Alpaca dataset, N=1 concurrent. Adapted from
scripts/smoke_10random_bins_alpaca_n1.py for this pod (sglang 0.5.10,
EAGLEWorker port -- see mvss_ext/eagle_worker_sglang0510.patched.py) with a
REDUCED scope (5 groups instead of 10) per an explicit request to keep this
measurement round short on a 70B model.

NPASS=3 (median over 3 passes per cell). Arms:
  - full_depth_unbudgeted_8 / full_depth_unbudgeted_2: control-file labels
    "echo_full"/budget_depth=8 and 2, RELABELED here because this port does
    NOT implement echo_full's row-budget mechanism (out of scope -- only
    entropy_gate/v4/v5/v6 were ported this session). Setting mode=echo_full
    against this server silently falls through to plain, unbudgeted
    full-depth-8 speculative decoding regardless of budget_depth, so both
    labels measure the SAME thing (a full-depth-8 baseline) -- included
    anyway, clearly labeled, rather than silently dropped, per explicit
    instruction.
  - entropy_gate, entropy_gate_v4 (depth=2), entropy_gate_v5 (depth=2,
    window=8), entropy_gate_v6 (depth=2, window=8): the four modes actually
    ported and verified working this session.
  - nospec: genuine no-spec decoding, requires a SEPARATE server
    (launch_server_llama33_70b_nospec.sh, no draft model loaded) -- run
    this script with --nospec against that server.

Captures per-step entropy (STEP_TIME_LOG sentinel-file mechanism) and
shrunk/switch state for entropy_gate_v4/v5/v6, same as the original script.
"""
import argparse
import asyncio
import json
import os
import statistics
import time

import aiohttp

CTRL = "/root/sglang_work/budget_control.json"
STEP_LOG_PATH = "/root/sglang_work/step_time_log.jsonl"
STEP_LOG_SENTINEL = "/root/sglang_work/step_time_log.enable"
MT = 256
N = 16  # group CONTENT size, same convention as the original repo scripts
N_CONCURRENT = 1
NPASS = 3
NUM_GROUPS = 5  # reduced from the repo's usual 10, per explicit request
URL = "http://127.0.0.1:30000/generate"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "prompts", "prompts_alpaca.json")) as f:
    ALL_PROMPTS = json.load(f)

import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

SPEC_ARMS = [
    "full_depth_unbudgeted_8",
    "full_depth_unbudgeted_2",
    "entropy_gate",
    "entropy_gate_v4",
    "entropy_gate_v5",
    "entropy_gate_v6",
]
NOSPEC_ARMS = ["nospec"]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_arm(label):
    if label in ("full_depth_unbudgeted_8", "full_depth_unbudgeted_2"):
        # NOT real echo_full (unimplemented in this port) -- mode=echo_full
        # falls through to plain full-depth-8 speculative decoding
        # regardless of budget_depth. Both labels measure the same thing.
        _write({"mode": "echo_full", "budget_depth": 8 if label.endswith("_8") else 2})
    elif label == "entropy_gate":
        _write({"mode": "entropy_gate", "entropy_gate_h_cutoff": 1.35,
                 "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v4":
        _write({"mode": "entropy_gate_v4", "entropy_gate_h_cutoff": 1.35,
                 "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v5":
        _write({"mode": "entropy_gate_v5", "entropy_gate_h_cutoff": 1.35,
                 "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v5_exit_window": 8,
                 "entropy_gate_v5_exit_saturation": 0.75, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v6":
        _write({"mode": "entropy_gate_v6", "entropy_gate_h_cutoff": 1.35,
                 "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v6_exit_window": 8,
                 "entropy_gate_bypass_enabled": True})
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
    h_vals = [row["h_mean"] for row in steps if row.get("h_mean") is not None]

    shrink_key_map = {"entropy_gate_v4": "v4_shrink", "entropy_gate_v5": "v5_shrink",
                       "entropy_gate_v6": "v6_shrink"}
    shrink_key = shrink_key_map.get(label)
    shrunk_flags = [row.get(shrink_key) for row in steps if shrink_key and row.get(shrink_key) is not None]
    sw_vals = [row["shape_switches"] for row in steps if row.get("shape_switches") is not None]
    flag_transitions = sum(1 for a, b in zip(shrunk_flags, shrunk_flags[1:]) if a != b)

    return {
        "gate_steps": len(shrunk_flags),
        "shrunk_frac": (sum(1 for f in shrunk_flags if f) / len(shrunk_flags) if shrunk_flags else None),
        "transitions_counter": ((sw_vals[-1] - sw_vals[0]) if len(sw_vals) >= 2 else (0 if sw_vals else None)),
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


async def measure(s, label, prompts, is_nospec):
    if not is_nospec:
        set_arm(label)
        await asyncio.sleep(0.5)
    await flush(s)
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
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nospec", action="store_true")
    args = parser.parse_args()
    is_nospec = args.nospec
    arms = NOSPEC_ARMS if is_nospec else SPEC_ARMS

    if not is_nospec and not os.path.exists(STEP_LOG_SENTINEL):
        open(STEP_LOG_SENTINEL, "w").close()
        print(f"[setup] created {STEP_LOG_SENTINEL}", flush=True)

    conn = aiohttp.TCPConnector(limit=64)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for gi, idxs in enumerate(GROUPS):
            prompts = [ALL_PROMPTS[i] for i in idxs[:N_CONCURRENT]]
            print(f"\n=== group {gi} (prompt idxs {idxs[:4]}..., using first {N_CONCURRENT}) ===", flush=True)
            all_results[gi] = {}
            for label in arms:
                for attempt in range(3):
                    try:
                        r = await measure(s, label, prompts, is_nospec)
                        break
                    except aiohttp.ClientConnectionError as e:
                        print(f"  {label:24s} connection error (attempt {attempt+1}/3): {e} -- retrying", flush=True)
                        await asyncio.sleep(5.0)
                else:
                    r = {"error": "server disconnected after 3 retries"}
                all_results[gi][label] = r
                if "error" in r:
                    print(f"  {label:24s} ERROR: {r['error']}", flush=True)
                else:
                    h_str = (f"h_avg={r['h_mean_avg']:.3f} (n={r['n_steps_logged']})"
                              if r['h_mean_avg'] is not None else "h=n/a")
                    mat_str = f"{r['mat']:.3f}" if r['mat'] is not None else "n/a"
                    st = ""
                    if r.get("gate_steps"):
                        st = (f"  shrunk={r['shrunk_frac']*100:.0f}% "
                              f"trans={r['transitions_flags']}/{r['gate_steps']}steps")
                    print(f"  {label:24s} tput={r['throughput']:7.2f} tok/s  e2e_p50={r['e2e_p50']*1000:7.1f}ms  "
                          f"MAT={mat_str}  {h_str}  fail={r['fail']}{st}", flush=True)

            suffix_partial = "nospec" if is_nospec else "spec"
            partial_path = os.path.join(ROOT, "results", f"llama33_70b_alpaca_n1_{suffix_partial}.json")
            with open(partial_path, "w") as pf:
                json.dump({"groups": GROUPS, "results": all_results}, pf, indent=2)

    suffix = "nospec" if is_nospec else "spec"
    out_path = os.path.join(ROOT, "results", f"llama33_70b_alpaca_n1_{suffix}.json")
    with open(out_path, "w") as f:
        json.dump({"groups": GROUPS, "results": all_results}, f, indent=2)
    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
