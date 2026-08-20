#!/usr/bin/env python3
"""priced_v2 (static budget) vs priced_v2+dynamic_budget vs echo_full.

Tests whether scaling budget_depth down under KV pressure (see
mvss_ext/sglang_budget_gate.py's `dynamic_budget` / `effective_budget_depth`)
recovers priced_v2's throughput sign-flips at n=128 without regressing its
clean n=64 win.

Motivation, from prior sweeps:
  - n=64, Poisson rate=[4,8,16]: priced_v2 beat echo_full on throughput
    everywhere (+0.86% to +1.66%). KV occupancy there stays low (mean
    0.21-0.25, see results/regime_diag.json) -- dynamic_budget should be a
    near no-op here (mostly below kv_low=0.30), so this cell is the
    regression check: dynamic_budget must not make n=64 worse.
  - n=128, Poisson rate=[4,8,16]: priced_v2 LOST on throughput at rate=4
    (-2.31%) and rate=16 (-1.25%), only won at rate=8 (+2.33%). KV occupancy
    there is mean 0.43-0.57 (max up to 0.85) -- squarely inside the
    kv_low=0.30/kv_high=0.80 interpolation band, where dynamic_budget
    actively shrinks the pool. This is the cell the fix targets.

Three arms per cell:
  - echo_full:    baseline (unchanged).
  - priced_v2:    static budget_depth=4, exactly as tested before.
  - priced_v2_dyn: same priced_v2 tau/floor/revival config, but
                   dynamic_budget=true (kv_low=0.30, kv_high=0.80,
                   depth_min_scale=0.75).

First run used depth_min_scale=0.5 and was a severe regression, not a
smaller edge: -10.6% to -15.8% throughput/MAT vs echo_full at n=128 (0.5
let the average row survive only 2 of 8 draft steps under KV pressure,
short of even the depth-2 tau checkpoint). Raised to 0.75 (floor at
budget_depth=3 of 8) -- retest before trusting further.

Requires: server launched with the dynamic_budget-patched eagle_worker_v2.py
installed (see mvss_ext/README.md) and --enable-metrics optional (KV
occupancy here comes from the in-process gate, not /metrics).
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["priced_v2", "priced_v2_dyn", "echo_full"]
NS = [64, 128]
RATES = [4, 8, 16]
MT = 256

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "priced_v2":
        base["mode"] = "priced_v2"
        base["revival_scale"] = 0.20
        base["revival_frac"] = 0.5
    elif label == "priced_v2_dyn":
        base["mode"] = "priced_v2"
        base["revival_scale"] = 0.20
        base["revival_frac"] = 0.5
        base["dynamic_budget"] = True
        base["kv_low"] = 0.30
        base["kv_high"] = 0.80
        base["depth_min_scale"] = 0.75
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
    return {
        "wall": wall,
        "ntok": meta.get("completion_tokens", 0),
        "verify": meta.get("spec_verify_ct", 0),
    }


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
    return {
        "fail": fail, "wall": wall, "n_ok": len(ok),
        "throughput": tot / wall,
        "mat": tot / ver if ver else None,
    }


async def measure(s, label, n, rate, mt, seed):
    set_arm(label)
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
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput"]
        all_med = {}

        for n in NS:
            for rate in RATES:
                pass_results = {}
                for p_idx in range(NPASS):
                    order = orders_for(ITEMS, p_idx)
                    for label in order:
                        seed = n * 13 + p_idx * 251 + rate * 977 + 7
                        r = await measure(s, label, n, rate, MT, seed=seed)
                        pass_results[(label, p_idx)] = r
                        if r:
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:15s} "
                                  f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} fail={r['fail']}")
                        else:
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:15s} FAILED")

                med = {}
                for label in ITEMS:
                    rs = [pass_results.get((label, p)) for p in range(NPASS)]
                    rs = [r for r in rs if r]
                    if len(rs) < 2:
                        continue
                    med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
                all_med[(n, rate)] = med

                print(f"\n=== n={n} rate={rate} per-arm MEDIAN over {NPASS} passes ===")
                for label in ITEMS:
                    if label in med:
                        m = med[label]
                        print(f"{label:15s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS))
                if "priced_v2" in med and "priced_v2_dyn" in med and "echo_full" in med:
                    base = med["echo_full"]
                    for label in ["priced_v2", "priced_v2_dyn"]:
                        a = med[label]
                        dt = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                        dm = 100 * (a["mat"] - base["mat"]) / base["mat"]
                        print(f"  {label} vs echo_full: throughput={dt:+.2f}%  mat={dm:+.2f}%")
                print()

        print("\n=== SUMMARY: throughput/MAT edge vs echo_full ===")
        print(f"{'n':>4} {'rate':>5} {'arm':15s} {'tput_diff':>10} {'mat_diff':>9}")
        for n in NS:
            for rate in RATES:
                med = all_med.get((n, rate), {})
                if "echo_full" not in med:
                    continue
                base = med["echo_full"]
                for label in ["priced_v2", "priced_v2_dyn"]:
                    if label not in med:
                        continue
                    a = med[label]
                    dt = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                    dm = 100 * (a["mat"] - base["mat"]) / base["mat"]
                    print(f"{n:4d} {rate:5d} {label:15s} {dt:+9.2f}% {dm:+8.2f}%")


asyncio.run(main())
