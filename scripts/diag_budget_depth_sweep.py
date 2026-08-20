#!/usr/bin/env python3
"""Sweep budget_depth for priced_v2 vs echo_full: does raising it widen
priced_v2's edge?

Motivation (scripts/diag_echo_full_scaling.py, GATE_DEBUG_STATS instrumentation):
at budget_depth=4 with speculative_num_steps=8, K_max=batch*4 is exhausted by
depth 3 on essentially EVERY draft call, at both n=32 and n=128 -- confirmed
via real per-depth gate stats, not inferred. That means depths 3-7 (5 of 8
steps, 62% of the tree) degenerate to "keep only the single best row" for
EVERY policy (echo_full, priced_v2, everything) -- the confidence-aware
selection that differentiates policies only ever gets to operate in depths
0-2. Both cap_bound_frac=0.000 (the hard budget cap never binds) and
tau_pass_rate NOT degrading with n rule out "batch size makes selection
noisier" as the mechanism -- the dead zone is structural, from budget_depth
being too small relative to speculative_num_steps, not from n.

Hypothesis: raising budget_depth extends how many depths stay "live" (tau/
floor still evaluated, revival still operates) before budget exhaustion,
giving priced_v2 more room to actually use its confidence-gated revival
advantage over echo_full's unconditional one. If the edge grows with
budget_depth, that confirms the dead zone was capping the comparison, not
just adding noise.

Tests budget_depth in [4, 6, 8] (8 = speculative_num_steps, so budget never
exhausts by depth alone -- upper bound on this effect) at a fixed n=64,
rate=8 (medium load, doesn't require batch size to also be swept). NPASS=5
medians, same harness pattern as the other diag_priced_v2_* scripts.

Requires: server launched with the current eagle_worker_v2.py installed (see
mvss_ext/README.md). GATE_DEBUG_STATS optional here (not read by this
script, just useful if you want to eyeball live gate behavior separately).
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["priced_v2", "echo_full"]
N = 64
RATE = 8
MT = 256
BUDGET_DEPTHS = [4, 6, 8]

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label, budget_depth):
    base = {"budget_depth": budget_depth, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "priced_v2":
        base["mode"] = "priced_v2"
        base["revival_scale"] = 0.20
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


async def measure(s, label, budget_depth, n, rate, mt, seed):
    set_arm(label, budget_depth)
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
        set_arm("echo_full", 4); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput"]
        all_med = {}

        for bd in BUDGET_DEPTHS:
            pass_results = {}
            for p_idx in range(NPASS):
                order = orders_for(ITEMS, p_idx)
                for label in order:
                    seed = bd * 1013 + p_idx * 251 + 7
                    r = await measure(s, label, bd, N, RATE, MT, seed=seed)
                    pass_results[(label, p_idx)] = r
                    if r:
                        print(f"[bd={bd} pass{p_idx}] {label:12s} MAT={r['mat']:.4f} "
                              f"tput={r['throughput']:7.2f} fail={r['fail']}")
                    else:
                        print(f"[bd={bd} pass{p_idx}] {label:12s} FAILED")

            med = {}
            for label in ITEMS:
                rs = [pass_results.get((label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) < 2:
                    continue
                med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
            all_med[bd] = med

            print(f"\n=== budget_depth={bd} per-arm MEDIAN over {NPASS} passes (n={N}, rate={RATE}) ===")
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

        print("\n=== SUMMARY: priced_v2 edge vs echo_full by budget_depth (n=64, rate=8) ===")
        for bd in BUDGET_DEPTHS:
            med = all_med.get(bd, {})
            if "priced_v2" in med and "echo_full" in med:
                a, b = med["priced_v2"], med["echo_full"]
                dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                print(f"budget_depth={bd}  throughput_diff={dt:+.2f}%  mat_diff={dm:+.2f}%")


asyncio.run(main())
