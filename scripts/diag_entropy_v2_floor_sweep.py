#!/usr/bin/env python3
"""Sweep entropy_v2's entropy_score_floor against echo_full.

entropy_score_floor=-1.0 (calibrated from a coarse bin-quantile read of
results/feature_log_uniform.jsonl) showed a consistent MAT deficit vs both
priced_v2 and echo_full across every completed n=64 cell in
scripts/diag_entropy_v2.py (rate=4: -2.31%, rate=8: -1.52%, rate=16 pass0
trending the same) -- the floor is too aggressive, same lesson as
dynamic_budget's depth_min_scale=0.5 mistake (see sglang_budget_gate.py's
TESTED AND REJECTED section). This sweeps the floor to find a gentler value
before re-running the full comparison.

Grid: -1.0 (current default), -1.5, -2.0, -2.5, -3.0 (progressively more
permissive -- fewer rows cut). Fixed at n=64, rate=8 (medium load), matching
the cell budget_depth/revival_scale sweeps used earlier for direct
comparability. NPASS=5 medians.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["entropy_v2", "echo_full"]
N = 64
RATE = 8
MT = 256
FLOORS = [-1.0, -1.5, -2.0, -2.5, -3.0]

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label, floor):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_v2":
        base["mode"] = "entropy_v2"
        base["entropy_lambda"] = 0.20
        base["entropy_score_floor"] = floor
    elif label == "echo_full":
        base["mode"] = "echo_full"
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt, delay):
    if delay > 0:
        await asyncio.sleep(delay)
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "ntok": meta.get("completion_tokens", 0), "verify": meta.get("spec_verify_ct", 0)}


async def run_cell(s, n, rate, mt, seed):
    import random
    rng = random.Random(seed)
    delays, t = [], 0.0
    for _ in range(n):
        delays.append(t)
        if rate:
            t += rng.expovariate(rate)
    prompts = [POOL[i % len(POOL)] for i in range(n)]
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt, d) for p, d in zip(prompts, delays)],
                               return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    return {"fail": fail, "wall": wall, "throughput": tot / wall, "mat": tot / ver if ver else None}


async def measure(s, label, floor, n, rate, mt, seed):
    set_arm(label, floor)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, max(4, n // 4), rate, min(24, mt), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, n, rate, mt, seed)


def orders_for(items, p_idx):
    rot = p_idx % len(items)
    return items[rot:] + items[:rot]


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("echo_full", -1.0); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput"]
        all_med = {}

        for floor in FLOORS:
            pass_results = {}
            for p_idx in range(NPASS):
                order = orders_for(ITEMS, p_idx)
                for label in order:
                    seed = int(abs(floor) * 1000) * 31 + p_idx * 251 + 7
                    r = await measure(s, label, floor, N, RATE, MT, seed=seed)
                    pass_results[(label, p_idx)] = r
                    if r:
                        print(f"[floor={floor} pass{p_idx}] {label:12s} MAT={r['mat']:.4f} "
                              f"tput={r['throughput']:7.2f} fail={r['fail']}")
                    else:
                        print(f"[floor={floor} pass{p_idx}] {label:12s} FAILED")

            med = {}
            for label in ITEMS:
                rs = [pass_results.get((label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) < 2:
                    continue
                med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
            all_med[floor] = med

            print(f"\n=== entropy_score_floor={floor} per-arm MEDIAN over {NPASS} passes (n={N}, rate={RATE}) ===")
            for label in ITEMS:
                if label in med:
                    m = med[label]
                    print(f"{label:12s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS))
            if "entropy_v2" in med and "echo_full" in med:
                a, b = med["entropy_v2"], med["echo_full"]
                dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                print(f"  entropy_v2 vs echo_full: throughput={dt:+.2f}%  mat={dm:+.2f}%")
            print()

        print("\n=== SUMMARY: entropy_v2 edge vs echo_full by entropy_score_floor (n=64, rate=8) ===")
        for floor in FLOORS:
            med = all_med.get(floor, {})
            if "entropy_v2" in med and "echo_full" in med:
                a, b = med["entropy_v2"], med["echo_full"]
                dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                print(f"floor={floor:5.1f}  throughput_diff={dt:+.2f}%  mat_diff={dm:+.2f}%")


asyncio.run(main())
