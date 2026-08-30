#!/usr/bin/env python3
"""Simple entropy_gate_h_cutoff calibration for Llama-3.3-70B-Instruct on
this pod (sglang 0.5.10, EAGLEWorker port -- see mvss_ext/
eagle_worker_sglang0510.patched.py).

Sweeps entropy_gate_h_cutoff over 5 values (1.2, 1.4, 1.5, 1.6, 1.7) in
entropy_gate mode, measures throughput at each, against the CURRENTLY
RUNNING server. Deliberately simpler than the repo's existing smoke_*.py
scripts (single dataset, single batch size, no NPASS median, no per-arm
comparison) -- this is a quick cutoff sweep, not a full measurement round.

Also writes entropy_gate_v5_exit_window=4 into a ready-to-use control-file
snippet at the end (does not itself run a v5 measurement -- v5's throughput
doesn't depend on h_cutoff the way entropy_gate's bypass decision does, so
mixing it into this sweep wouldn't answer this question -- the print at
the end just gives the exact JSON to drop in when you want to switch to v5
with window=4 live).
"""
import asyncio
import json
import os
import statistics
import time

import aiohttp

CTRL = "/root/sglang_work/budget_control.json"
STEP_LOG_PATH = "/root/sglang_work/step_time_log.jsonl"
STEP_LOG_SENTINEL = "/root/sglang_work/step_time_log.enable"
URL = "http://127.0.0.1:30000/generate"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MT = 128
N_CONCURRENT = 8
CUTOFFS = [1.2, 1.4, 1.5, 1.6, 1.7]

with open(os.path.join(ROOT, "prompts", "prompts_alpaca.json")) as f:
    ALL_PROMPTS = json.load(f)

import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
PROMPTS = [ALL_PROMPTS[i] for i in sorted(_pool[:N_CONCURRENT])]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_cutoff(h_cutoff):
    _write({
        "mode": "entropy_gate",
        "entropy_gate_h_cutoff": h_cutoff,
        "entropy_gate_bypass_enabled": True,
    })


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


async def measure_cutoff(s, h_cutoff):
    set_cutoff(h_cutoff)
    await asyncio.sleep(0.5)
    await flush(s)
    start_line = line_count()
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, MT) for p in PROMPTS], return_exceptions=True)
    wall = time.monotonic() - t0
    steps = read_lines_from(start_line)

    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return {"h_cutoff": h_cutoff, "error": "all requests failed", "fail": fail}

    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    h_vals = [row["h_mean"] for row in steps if row.get("h_mean") is not None]
    bypass_flags = [row["bypass"] for row in steps if row.get("bypass") is not None]

    return {
        "h_cutoff": h_cutoff,
        "fail": fail,
        "throughput": tot / wall,
        "mat": (tot / ver) if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "bypass_frac": (sum(1 for f in bypass_flags if f) / len(bypass_flags)
                        if bypass_flags else None),
        "h_mean_avg": statistics.mean(h_vals) if h_vals else None,
        "n_steps_logged": len(steps),
    }


async def main():
    if not os.path.exists(STEP_LOG_SENTINEL):
        open(STEP_LOG_SENTINEL, "w").close()
        print(f"[setup] created {STEP_LOG_SENTINEL}")

    results = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as s:
        for h_cutoff in CUTOFFS:
            print(f"--- measuring entropy_gate_h_cutoff={h_cutoff} ---")
            r = await measure_cutoff(s, h_cutoff)
            results.append(r)
            print(json.dumps(r, indent=2))

    print("\n=== SUMMARY ===")
    print(f"{'h_cutoff':>10} {'tput (tok/s)':>14} {'mat':>8} {'e2e_p50 (s)':>12} {'bypass_frac':>12}")
    for r in results:
        if "error" in r:
            print(f"{r['h_cutoff']:>10} ERROR: {r['error']}")
            continue
        print(f"{r['h_cutoff']:>10} {r['throughput']:>14.2f} "
              f"{(r['mat'] or 0):>8.3f} {(r['e2e_p50'] or 0):>12.3f} "
              f"{(r['bypass_frac'] or 0):>12.3f}")

    out_path = os.path.join(ROOT, "results", "h_cutoff_calibration_llama33_70b.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")

    print("\n=== entropy_gate_v5 with exit_window=4 (as requested) ===")
    print("Drop this into", CTRL, "to run v5 with the smaller window:")
    print(json.dumps({
        "mode": "entropy_gate_v5",
        "entropy_gate_h_cutoff": 1.35,
        "entropy_gate_v4_shrunk_depth": 2,
        "entropy_gate_bypass_enabled": True,
        "entropy_gate_v5_exit_window": 4,
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
