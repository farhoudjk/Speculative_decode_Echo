#!/usr/bin/env python3
"""priced_v2 vs echo_full, humaneval, n=64, Poisson arrival rate sweep.

The batch-size sweep so far (n=32/64/128/256, all closed-batch: every
request submitted at once modulo a Poisson jitter at a fixed rate=16) showed
priced_v2 beating echo_full everywhere but only by 0.4-1.6% on
throughput/MAT -- not enough to be interesting on its own. rate=16 was one
specific arrival-intensity choice; it doesn't say whether the edge holds,
grows, or vanishes under lighter or heavier concurrent load.

This sweeps Poisson arrival rate (mean requests/sec, via
rng.expovariate(rate) inter-arrival delays -- same mechanism as the other
diag_priced_v2* scripts, just varied instead of fixed at 16) at a fixed
n=64, rates = [4, 8, 16]:
  - rate=4:  light load, requests trickle in, most finish before the next
    arrives -- little budget contention expected, revival's fix may not
    matter much (predicts an edge close to the n=32 case).
  - rate=8:  medium load.
  - rate=16: heavy/bursty load, closer to a closed batch -- same rate used
    in every prior diag_priced_v2* script, included here as the anchor
    point tying this sweep back to the n=64 result already measured
    (+1.45% throughput, +1.23% MAT).

Higher rate = requests arrive faster = more concurrent in-flight requests =
more contention for the shared K_max budget pool = the regime where
priced_v2's stricter revival (vs echo_full's/priced_scaled_full's
unconditional revival) should matter most. If the edge grows with rate,
that's evidence the fix is really about budget contention, not batch size
per se.

Requires the server running with GATE_DEBUG_STATS=1 in its environment; set
GATE_DEBUG_STATS_PATH if not using the default
/home/ubuntu/sglang_work/gate_debug_stats.json.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["priced_v2", "echo_full"]
N = 64
RATES = [4, 8, 16]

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
        "proposed": meta.get("spec_num_proposed_drafts", 0),
        "accept_rate": meta.get("spec_accept_rate"),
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
    prop = sum(r["proposed"] for r in ok)
    return {
        "fail": fail, "wall": wall, "n_ok": len(ok),
        "throughput": tot / wall,
        "mat": tot / ver if ver else None,
        "proposed_per_round": prop / ver if ver else None,
        "accept_rate_mean": statistics.mean([r["accept_rate"] for r in ok if r["accept_rate"] is not None]),
        "wall_per_req_mean": statistics.mean([r["wall"] for r in ok]),
        "wall_per_req_p95": sorted([r["wall"] for r in ok])[int(len(ok) * 0.95)],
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

        MT = 256
        METRICS = ["mat", "proposed_per_round", "accept_rate_mean", "throughput",
                   "wall_per_req_mean", "wall_per_req_p95"]

        all_med = {}
        for rate in RATES:
            pass_results = {}
            for p_idx in range(NPASS):
                order = orders_for(ITEMS, p_idx)
                for label in order:
                    seed = N * 13 + p_idx * 251 + rate * 977 + 7
                    r = await measure(s, label, N, rate, MT, seed=seed)
                    pass_results[(label, p_idx)] = r
                    if r:
                        print(f"[rate{rate:2d} pass{p_idx}] {label:19s} "
                              f"MAT={r['mat']:.4f} proposed/round={r['proposed_per_round']:.3f} "
                              f"accept_rate={r['accept_rate_mean']:.4f} tput={r['throughput']:7.2f} "
                              f"wall/req_mean={r['wall_per_req_mean']:.3f}s p95={r['wall_per_req_p95']:.3f}s "
                              f"fail={r['fail']}")
                    else:
                        print(f"[rate{rate:2d} pass{p_idx}] {label:19s} FAILED")

            med = {}
            for label in ITEMS:
                rs = [pass_results.get((label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) < 2:
                    continue
                med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
            all_med[rate] = med
            print(f"\n=== rate={rate} per-arm MEDIAN over {NPASS} passes (n={N}) ===")
            for label in ITEMS:
                if label in med:
                    m = med[label]
                    print(f"{label:19s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS))
            if "priced_v2" in med and "echo_full" in med:
                a, b = med["priced_v2"], med["echo_full"]
                print(f"  priced_v2 vs echo_full @ rate={rate}:")
                for k in METRICS:
                    d = 100 * (a[k] - b[k]) / b[k] if b[k] else float("nan")
                    print(f"    {k:22s} priced_v2={a[k]:.4f}  echo_full={b[k]:.4f}  diff={d:+.2f}%")
            print()

        print("\n=== SUMMARY: priced_v2 vs echo_full throughput/MAT edge across rates (n=64) ===")
        for rate in RATES:
            med = all_med.get(rate, {})
            if "priced_v2" in med and "echo_full" in med:
                a, b = med["priced_v2"], med["echo_full"]
                dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                print(f"rate={rate:2d}  throughput_diff={dt:+.2f}%  mat_diff={dm:+.2f}%")


asyncio.run(main())
