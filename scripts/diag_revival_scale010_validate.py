#!/usr/bin/env python3
"""Validate revival_scale=0.10 at n=128 -- the weak spot this whole
investigation started from -- and n=64 (regression check).

scripts/diag_revival_sweep.py found revival_scale=0.10 (revival_frac=0.5
unchanged) gives priced_v2 +2.05% throughput / +0.37% MAT vs echo_full at
n=64/rate=8 -- the best point in a 5-point grid around the untuned defaults
(revival_scale=0.20 was flat/negative). That's a single cell; this script
checks whether the edge holds (or grows, matching priced_v2's original
motivation of doing better specifically under budget contention) across the
n x rate grid that showed the original sign-flips: n=64 rate=[4,8,16] (should
stay positive, per the ORIGINAL priced_v2 vs echo_full run before any of
today's re-tuning) and n=128 rate=[4,8,16] (previously sign-flipped:
-2.31%/+2.33%/-1.25% throughput at revival_scale=0.20).

Two arms: priced_v2 with revival_scale=0.10 (candidate) vs echo_full
(baseline). NPASS=5 medians.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["priced_v2_rs010", "echo_full"]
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
    if label == "priced_v2_rs010":
        base["mode"] = "priced_v2"
        base["revival_scale"] = 0.10
        base["revival_frac"] = 0.5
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
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:16s} "
                                  f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} fail={r['fail']}")
                        else:
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:16s} FAILED")

                med = {}
                for label in ITEMS:
                    rs_ = [pass_results.get((label, p)) for p in range(NPASS)]
                    rs_ = [r for r in rs_ if r]
                    if len(rs_) < 2:
                        continue
                    med[label] = {k: statistics.median([r[k] for r in rs_]) for k in METRICS}
                all_med[(n, rate)] = med

                print(f"\n=== n={n} rate={rate} per-arm MEDIAN over {NPASS} passes ===")
                for label in ITEMS:
                    if label in med:
                        m = med[label]
                        print(f"{label:16s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS))
                if "priced_v2_rs010" in med and "echo_full" in med:
                    a, b = med["priced_v2_rs010"], med["echo_full"]
                    dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                    dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                    print(f"  priced_v2_rs010 vs echo_full: throughput={dt:+.2f}%  mat={dm:+.2f}%")
                print()

        print("\n=== SUMMARY: priced_v2 (revival_scale=0.10) edge vs echo_full ===")
        for n in NS:
            for rate in RATES:
                med = all_med.get((n, rate), {})
                if "priced_v2_rs010" in med and "echo_full" in med:
                    a, b = med["priced_v2_rs010"], med["echo_full"]
                    dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                    dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                    print(f"n={n:4d} rate={rate:2d}  throughput_diff={dt:+.2f}%  mat_diff={dm:+.2f}%")


asyncio.run(main())
