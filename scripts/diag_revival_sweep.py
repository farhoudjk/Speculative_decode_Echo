#!/usr/bin/env python3
"""Sweep priced_v2's own revival_scale x revival_frac against echo_full.

Motivation: revival_scale=0.20 and revival_frac=0.5 have been priced_v2's
defaults since it was introduced (see mvss_ext/sglang_budget_gate.py) but
were never actually tuned -- the module docstring only says they're picked
"strictly more conservative than priced_scaled_full's revival while still
doing SOME width recovery", not derived from any sweep. Meanwhile:
  - scripts/diag_budget_depth_sweep.py just showed raising budget_depth
    (4/6/8) does NOT widen priced_v2's edge over echo_full -- it stays flat
    to slightly negative throughout. That rules out "not enough depth to
    differentiate" as the bottleneck.
  - scripts/diag_priced_v2_dynamic_budget.py showed throttling the WHOLE
    budget pool under KV pressure is actively harmful -- it fights
    priced_v2's own revival mechanism.
Both results point at revival itself (not budget_depth, not a KV-aware
global throttle) as the actual lever worth tuning, since it's priced_v2's
one true structural difference from echo_full's unconditional revival.

revival_scale controls how strict the revival floor is (a cut row is only
revival-eligible if confidence > revival_scale * tau_at(depth); must stay >
floor_scale=0.05 or it stops meaning anything). revival_frac controls how
much of freed slack per step goes to width revival vs rolling over to depth
extension for survivors.

Grid (5 points, mostly holding one axis at the current default while
varying the other, plus one joint point):
  - revival_scale x revival_frac:
      (0.20, 0.5)  current default -- baseline point, already measured
      (0.10, 0.5)  looser revival floor, same frac
      (0.35, 0.5)  stricter revival floor, same frac
      (0.20, 0.25) same floor, less slack spent on width
      (0.20, 0.75) same floor, more slack spent on width

Fixed at n=64, rate=8 (medium load), matching diag_budget_depth_sweep.py's
cell for direct comparability. NPASS=5 medians.

Requires: server launched with current eagle_worker_v2.py installed.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
N = 64
RATE = 8
MT = 256
BUDGET_DEPTH = 4

GRID = [
    (0.20, 0.50),
    (0.10, 0.50),
    (0.35, 0.50),
    (0.20, 0.25),
    (0.20, 0.75),
]
ITEMS = ["priced_v2", "echo_full"]

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label, revival_scale, revival_frac):
    base = {"budget_depth": BUDGET_DEPTH, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "priced_v2":
        base["mode"] = "priced_v2"
        base["revival_scale"] = revival_scale
        base["revival_frac"] = revival_frac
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


async def measure(s, label, revival_scale, revival_frac, n, rate, mt, seed):
    set_arm(label, revival_scale, revival_frac)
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
        set_arm("echo_full", 0.20, 0.50); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput"]
        all_med = {}

        for rs, rf in GRID:
            pass_results = {}
            for p_idx in range(NPASS):
                order = orders_for(ITEMS, p_idx)
                for label in order:
                    seed = int(rs * 1000) * 31 + int(rf * 1000) * 7 + p_idx * 251 + 7
                    r = await measure(s, label, rs, rf, N, RATE, MT, seed=seed)
                    pass_results[(label, p_idx)] = r
                    if r:
                        print(f"[rs={rs} rf={rf} pass{p_idx}] {label:12s} MAT={r['mat']:.4f} "
                              f"tput={r['throughput']:7.2f} fail={r['fail']}")
                    else:
                        print(f"[rs={rs} rf={rf} pass{p_idx}] {label:12s} FAILED")

            med = {}
            for label in ITEMS:
                rs_ = [pass_results.get((label, p)) for p in range(NPASS)]
                rs_ = [r for r in rs_ if r]
                if len(rs_) < 2:
                    continue
                med[label] = {k: statistics.median([r[k] for r in rs_]) for k in METRICS}
            all_med[(rs, rf)] = med

            print(f"\n=== revival_scale={rs} revival_frac={rf} per-arm MEDIAN over {NPASS} passes ===")
            for label in ITEMS:
                if label in med:
                    m = med[label]
                    print(f"{label:12s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS))
            if "priced_v2" in med and "echo_full" in med:
                a, b = med["priced_v2"], med["echo_full"]
                dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                print(f"  priced_v2 vs echo_full: throughput={dt:+.2f}%  mat={dm:+.2f}%")
            print()

        print("\n=== SUMMARY: priced_v2 edge vs echo_full by (revival_scale, revival_frac) ===")
        for rs, rf in GRID:
            med = all_med.get((rs, rf), {})
            if "priced_v2" in med and "echo_full" in med:
                a, b = med["priced_v2"], med["echo_full"]
                dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                print(f"revival_scale={rs:.2f} revival_frac={rf:.2f}  throughput_diff={dt:+.2f}%  mat_diff={dm:+.2f}%")


asyncio.run(main())
