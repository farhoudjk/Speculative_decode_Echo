#!/usr/bin/env python3
"""priced_v2 vs priced_scaled_full vs echo_full, humaneval, n=256.

Follows up on results/diagnostic_report.html, which proved priced_scaled_full
collapses onto echo_full's exact row selection at n=128/budget_depth=4 --
Priority-2 revival there is unconditional, so at shallow depths (where slack
>= n almost always) it backfills 100% of what the floor just cut, erasing the
one place the two policies actually differ.

priced_v2 (mvss_ext/sglang_budget_gate.py) fixes this with two knobs:
  - revival_scale: a cut row is only revival-eligible above
    revival_scale * tau_at(depth) -- hopeless rows stay cut regardless of
    slack.
  - revival_frac: caps how much of the freed slack revival can spend per
    step, leaving the rest to roll over to depth extension for survivors.

This script checks two things at n=256:
  1. Does priced_v2 actually keep FEWER rows than priced_scaled_full at
     shallow depths (i.e. does the fix change gate behavior at all, not just
     in unit tests)? Needs GATE_DEBUG_STATS=1 on the server.
  2. Does that translate into a throughput/MAT edge over echo_full where
     priced_scaled_full currently loses (n=256, per repo history: -23%)?

Requires the server running with GATE_DEBUG_STATS=1 in its environment; set
GATE_DEBUG_STATS_PATH if not using the default
/home/ubuntu/sglang_work/gate_debug_stats.json. This script does NOT read
that file itself (it can be inspected separately after the run) -- it only
drives the arms and reports the same wall-clock/MAT/proposed metrics as
diag_priced_scaled_full_vs_echo_full.py for direct comparison.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["priced_v2", "priced_scaled_full", "echo_full"]
N = 256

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
    elif label == "priced_scaled_full":
        base["mode"] = "priced_scaled_full"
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
    rate = 16
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, rate, 24, 999)  # global warm, discarded

        MT = 256
        pass_results = {}
        for p_idx in range(NPASS):
            order = orders_for(ITEMS, p_idx)
            for label in order:
                seed = N * 13 + p_idx * 251 + 7
                r = await measure(s, label, N, rate, MT, seed=seed)
                pass_results[(label, p_idx)] = r
                if r:
                    print(f"[pass{p_idx}] {label:19s} "
                          f"MAT={r['mat']:.4f} proposed/round={r['proposed_per_round']:.3f} "
                          f"accept_rate={r['accept_rate_mean']:.4f} tput={r['throughput']:7.2f} "
                          f"wall/req_mean={r['wall_per_req_mean']:.3f}s p95={r['wall_per_req_p95']:.3f}s "
                          f"fail={r['fail']}")
                else:
                    print(f"[pass{p_idx}] {label:19s} FAILED")

        print("\n=== per-arm MEDIAN over passes (n=256) ===")
        METRICS = ["mat", "proposed_per_round", "accept_rate_mean", "throughput",
                   "wall_per_req_mean", "wall_per_req_p95"]
        med = {}
        for label in ITEMS:
            rs = [pass_results.get((label, p)) for p in range(NPASS)]
            rs = [r for r in rs if r]
            if len(rs) < 2:
                continue
            m = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
            med[label] = m
            print(f"{label:19s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS))

        print("\n=== priced_v2 vs echo_full (target: beat this) ===")
        if "priced_v2" in med and "echo_full" in med:
            a, b = med["priced_v2"], med["echo_full"]
            for k in METRICS:
                d = 100 * (a[k] - b[k]) / b[k] if b[k] else float("nan")
                print(f"    {k:22s} priced_v2={a[k]:.4f}  echo_full={b[k]:.4f}  diff={d:+.2f}%")

        print("\n=== priced_v2 vs priced_scaled_full (did the revival fix help?) ===")
        if "priced_v2" in med and "priced_scaled_full" in med:
            a, b = med["priced_v2"], med["priced_scaled_full"]
            for k in METRICS:
                d = 100 * (a[k] - b[k]) / b[k] if b[k] else float("nan")
                print(f"    {k:22s} priced_v2={a[k]:.4f}  priced_scaled_full={b[k]:.4f}  diff={d:+.2f}%")


asyncio.run(main())
