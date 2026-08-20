#!/usr/bin/env python3
"""entropy_v5 (per-request adaptive tau) vs entropy_v6 (batch-composition
adaptive budget_depth) vs echo_full.

entropy_v5: same tau[depth] schedule and row-survival rule as echo_full, but
tau is scaled PER ROW by a multiplier derived from that row's own depth-0
entropy (captured once, held fixed for the request). A request that looked
easy from the start gets a lower effective tau (survives longer); one that
looked hard gets a higher effective tau (cut sooner). Untested axis: every
other mode applies one global tau to the whole batch regardless of
per-request difficulty.

entropy_v6: same row-survival rule as echo_full, but budget_depth itself is
scaled by the ACTIVE BATCH's mean depth-0 entropy (read once per draft call,
before any gating). Mostly-confident batch -> deeper budget_depth (afford to
go deeper); mostly-uncertain batch -> shallower (spend the pool on width
instead). Different signal from dynamic_budget (TESTED AND REJECTED --
scaled on KV occupancy, a resource-pressure signal, not difficulty).

Both calibrated from results/feature_log_uniform.jsonl: h_ref=1.372 is the
real measured median h_mean (n=14738), not a guess.

priced_v2/entropy_v2/entropy_v3/entropy_v4 omitted here -- their numbers are
already well established from earlier runs; this run focuses GPU time on the
two new arms actually being tested.

Alpaca (chat/instruction) prompts, same rationale as diag_entropy_v4.py --
HumanEval's low-entropy code completions barely exercise entropy-gated arms.

Three arms, n=[64,128] x rate=[4,8,16], NPASS=5 medians -- same grid as
every other diag_entropy_*.py for direct comparability.
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["entropy_v5", "entropy_v6", "echo_full"]
NS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["64", "128"])]
RATES = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["4", "8", "16"])]
MT = 256

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_alpaca.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_v5":
        base["mode"] = "entropy_v5"
        base["entropy_v5_h_ref"] = 1.372
        base["entropy_v5_sensitivity"] = 0.5
        base["entropy_v5_mult_min"] = 0.5
        base["entropy_v5_mult_max"] = 2.0
    elif label == "entropy_v6":
        base["mode"] = "entropy_v6"
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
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
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:12s} "
                                  f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} fail={r['fail']}")
                        else:
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:12s} FAILED")

                med = {}
                for label in ITEMS:
                    rs = [pass_results.get((label, p)) for p in range(NPASS)]
                    rs = [r for r in rs if r]
                    if len(rs) < 2:
                        continue
                    med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
                all_med[(n, rate)] = med

                # PAIRED per-pass diff, not diff-of-independently-taken-medians:
                # median(arm_tput) and median(echo_tput) can each come from a
                # DIFFERENT pass (small n=5 samples decouple easily), so the
                # "diff of medians" below can silently compare mismatched
                # passes. This instead diffs arm vs echo WITHIN each pass
                # (same seed base, same n/rate, adjacent in time -- the actual
                # paired comparison the experiment design intends) and
                # averages those. Keep both printed: the discrepancy between
                # them is itself informative about how noisy medians of n=5
                # can be.
                paired = {}
                for label in ["entropy_v5", "entropy_v6"]:
                    dt_list, dm_list = [], []
                    for p in range(NPASS):
                        e = pass_results.get(("echo_full", p))
                        a = pass_results.get((label, p))
                        if e and a:
                            dt_list.append(100 * (a["throughput"] - e["throughput"]) / e["throughput"])
                            dm_list.append(100 * (a["mat"] - e["mat"]) / e["mat"])
                    if dt_list:
                        paired[label] = {
                            "tput_mean": statistics.mean(dt_list),
                            "mat_mean": statistics.mean(dm_list),
                            "n": len(dt_list),
                        }

                print(f"\n=== n={n} rate={rate} per-arm MEDIAN over {NPASS} passes ===")
                for label in ITEMS:
                    if label in med:
                        m = med[label]
                        print(f"{label:12s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS))
                base = med.get("echo_full")
                if base:
                    for label in ["entropy_v5", "entropy_v6"]:
                        if label in med:
                            a = med[label]
                            dt = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                            dm = 100 * (a["mat"] - base["mat"]) / base["mat"]
                            print(f"  {label:12s} vs echo_full (diff-of-medians): throughput={dt:+.2f}%  mat={dm:+.2f}%")
                        if label in paired:
                            pr = paired[label]
                            print(f"  {label:12s} vs echo_full (mean-of-paired-diffs, n={pr['n']}): "
                                  f"throughput={pr['tput_mean']:+.2f}%  mat={pr['mat_mean']:+.2f}%")
                print()

        print("\n=== SUMMARY: edge vs echo_full ===")
        print(f"{'n':>4} {'rate':>5} {'arm':12s} {'tput_diff':>10} {'mat_diff':>9}")
        for n in NS:
            for rate in RATES:
                med = all_med.get((n, rate), {})
                if "echo_full" not in med:
                    continue
                base = med["echo_full"]
                for label in ["entropy_v5", "entropy_v6"]:
                    if label not in med:
                        continue
                    a = med[label]
                    dt = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                    dm = 100 * (a["mat"] - base["mat"]) / base["mat"]
                    print(f"{n:4d} {rate:5d} {label:12s} {dt:+9.2f}% {dm:+8.2f}%")


asyncio.run(main())
