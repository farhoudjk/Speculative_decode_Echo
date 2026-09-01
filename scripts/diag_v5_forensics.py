#!/usr/bin/env python3
"""Forensic per-step trace for entropy_gate_v4/v5/v6/echo_full_bd8 (spec
server) plus no-spec, all on the SAME group (group 6 of the seed=101,
N=20 groups -- picked because it showed the most dramatic v5 behavior:
100% shrunk_frac, zero exits in the whole measurement window).

Answers directly: how many decode STEPS does each arm take; what
speculative_num_steps (drafted depth) does v5 actually run per step, not
just its own "shrunk" self-report; what are draft_elapsed_s/verify_elapsed_s
per step; and how does that compare to no-spec's mean per-token latency
(no-spec has no draft/verify split -- one token per forward pass, so its
ITL proxy is e2e_latency / completion_tokens).

Must be run TWICE: once against the currently-running speculative server
(default), once with --nospec against the no-spec server (manual swap,
same as the other scripts in this repo -- see launch_server_llama31*.sh).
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
TAU = "0:0.725,2:0.124,4:0.011"
MT = 64
URL = "http://127.0.0.1:30000/generate"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    ALL_PROMPTS = json.load(f)

# Group 6 of the N=20, seed=101 groups (see smoke_10random_bins_v6_n20.py)
GROUP_IDXS = [14, 23, 31, 40, 52, 64, 89, 102, 115, 122, 176, 182, 185, 192, 199, 213, 220, 222, 225, 227]
PROMPTS = [ALL_PROMPTS[i] for i in GROUP_IDXS]

ARMS = ["echo_full_bd8", "echo_full_bd2", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_arm(label):
    if label == "echo_full_bd8":
        _write({**BASE, "mode": "echo_full", "budget_depth": 8})
    elif label == "echo_full_bd2":
        _write({**BASE, "mode": "echo_full", "budget_depth": 2})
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


async def measure_spec(s, label):
    set_arm(label)
    await asyncio.sleep(0.5)
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, MT)) for p in PROMPTS], return_exceptions=True)
    await flush(s)

    start_line = line_count()
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, MT) for p in PROMPTS], return_exceptions=True)
    wall = time.monotonic() - t0
    steps = read_lines_from(start_line)

    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)

    draft_times = [st["draft_elapsed_s"] for st in steps if st.get("draft_elapsed_s") is not None]
    verify_times = [st["verify_elapsed_s"] for st in steps if st.get("verify_elapsed_s") is not None]
    spec_steps_vals = [st["spec_steps"] for st in steps if st.get("spec_steps") is not None]
    shrunk_flags = [st.get("shrunk") for st in steps if st.get("shrunk") is not None]
    accept_lens = [st["mean_accept_len"] for st in steps if st.get("mean_accept_len") is not None]

    # split by shrunk vs full, using the "shrunk" flag as ground truth
    shrunk_steps = [st for st in steps if st.get("shrunk") is True]
    full_steps = [st for st in steps if st.get("shrunk") is False]

    def sub_stats(sub, key):
        vals = [st[key] for st in sub if st.get(key) is not None]
        return {"n": len(vals), "mean": statistics.mean(vals) if vals else None,
                "min": min(vals) if vals else None, "max": max(vals) if vals else None}

    elapsed_vals = [st["elapsed_s"] for st in steps if st.get("elapsed_s") is not None]
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]

    return {
        "label": label,
        "fail": fail,
        "throughput": tot / wall,
        "mat": (tot / ver) if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "step_elapsed_s_mean": statistics.mean(elapsed_vals) if elapsed_vals else None,
        "n_decode_steps": len(steps),
        "spec_steps_dist": {
            "values_seen": sorted(set(spec_steps_vals)),
            "mean": statistics.mean(spec_steps_vals) if spec_steps_vals else None,
        },
        "shrunk_frac": (sum(1 for f in shrunk_flags if f) / len(shrunk_flags)) if shrunk_flags else None,
        "draft_elapsed_all": {"n": len(draft_times), "mean": statistics.mean(draft_times) if draft_times else None},
        "verify_elapsed_all": {"n": len(verify_times), "mean": statistics.mean(verify_times) if verify_times else None},
        "accept_len_all": {"n": len(accept_lens), "mean": statistics.mean(accept_lens) if accept_lens else None},
        "shrunk_steps": {
            "n": len(shrunk_steps),
            "spec_steps": sub_stats(shrunk_steps, "spec_steps"),
            "draft_elapsed_s": sub_stats(shrunk_steps, "draft_elapsed_s"),
            "verify_elapsed_s": sub_stats(shrunk_steps, "verify_elapsed_s"),
            "elapsed_s": sub_stats(shrunk_steps, "elapsed_s"),
            "mean_accept_len": sub_stats(shrunk_steps, "mean_accept_len"),
        },
        "full_steps": {
            "n": len(full_steps),
            "spec_steps": sub_stats(full_steps, "spec_steps"),
            "draft_elapsed_s": sub_stats(full_steps, "draft_elapsed_s"),
            "verify_elapsed_s": sub_stats(full_steps, "verify_elapsed_s"),
            "elapsed_s": sub_stats(full_steps, "elapsed_s"),
            "mean_accept_len": sub_stats(full_steps, "mean_accept_len"),
        },
        "raw_step_sample": steps[:5],
    }


async def measure_nospec(s):
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, MT)) for p in PROMPTS], return_exceptions=True)
    await flush(s)

    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, MT) for p in PROMPTS], return_exceptions=True)
    wall = time.monotonic() - t0

    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    tot = sum(r["ntok"] for r in ok)
    # ITL proxy: e2e_latency / completion_tokens per request, since no-spec
    # is exactly one forward pass per output token (no draft/verify split).
    itl_vals = [r["e2e"] / r["ntok"] for r in ok if r["e2e"] and r["ntok"]]

    return {
        "label": "nospec",
        "fail": fail,
        "throughput": tot / wall,
        "n_requests": len(ok),
        "itl_proxy_s": {
            "n": len(itl_vals),
            "mean": statistics.mean(itl_vals) if itl_vals else None,
            "min": min(itl_vals) if itl_vals else None,
            "max": max(itl_vals) if itl_vals else None,
        },
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nospec", action="store_true")
    args = parser.parse_args()

    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=1800)) as s:
        if args.nospec:
            r = await measure_nospec(s)
            print(json.dumps(r, indent=2))
            out_path = os.path.join(ROOT, "results", "diag_v5_forensics_nospec.json")
            with open(out_path, "w") as f:
                json.dump(r, f, indent=2)
            print(f"\nsaved to {out_path}")
        else:
            all_r = {}
            for label in ARMS:
                r = await measure_spec(s, label)
                all_r[label] = r
                print(f"\n=== {label} ===")
                print(json.dumps({k: v for k, v in r.items() if k != "raw_step_sample"}, indent=2))
            out_path = os.path.join(ROOT, "results", "diag_v5_forensics_spec.json")
            with open(out_path, "w") as f:
                json.dump(all_r, f, indent=2)
            print(f"\nsaved to {out_path}")


asyncio.run(main())
