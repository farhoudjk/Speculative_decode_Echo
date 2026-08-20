#!/usr/bin/env python3
"""entropy_v4 vs entropy_v2 (tuned) vs echo_full.

entropy_v4: per-STEP (non-cumulative) floor on step_top1 -- cut a branch the
instant its CURRENT depth's top-1 candidate probability drops below
entropy_v4_pmax_floor, instead of entropy_v2's cumulative entropy-penalized
score floor. Motivated by a "terminate on local signal collapse" proposal;
scoped down to reuse the already-computed step_top1 signal (no new training,
no intra-forward-pass hook / mid-layer probe -- that part of the original
proposal needs ragged batching inside one draft step, out of scope, same
class of rewrite as the A* proposal and entropy_v3's width narrowing).

Floor (0.15) calibrated from results/feature_log_uniform.jsonl: pmax_min
bucketed against accept_len is a clean monotonic gradient, no cliff --
[0.1,0.2)->2.87, [0.2,0.3)->3.23, [0.3,0.4)->3.66, [0.4,0.6)->3.97,
[0.6,1.0)->4.40 mean accept_len. 0.15 sits just below the [0.1,0.2) bucket's
lower edge, deliberately conservative on a first pass.

Uses the ALPACA (chat/instruction) prompt set, not HumanEval -- the earlier
tree-comparison report showed HumanEval's low-entropy code-completion
continuations barely exercise entropy-gated arms; Alpaca's open-ended
answers produced real, visible divergence between echo_full and entropy_v3
where HumanEval showed almost none. Same rationale applies here.

Three arms, n=[64,128] x rate=[4,8,16], NPASS=5 medians -- same grid as
diag_entropy_v3.py for direct comparability (throughput/MAT only; the
separate diag_latency_echo_vs_entropy.py showed entropy_v3 has no consistent
ITL/e2e edge over echo_full at n=64, sign-flipping across rates -- consistent
with narrow_width/select() gating never changing tensor shapes, only which
candidates occupy fixed slots).
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["entropy_v4", "entropy_v2", "echo_full"]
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
    if label == "entropy_v4":
        base["mode"] = "entropy_v4"
        base["entropy_v4_pmax_floor"] = 0.15
    elif label == "entropy_v2":
        base["mode"] = "entropy_v2"
        base["entropy_lambda"] = 0.20
        base["entropy_score_floor"] = -1.5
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

                print(f"\n=== n={n} rate={rate} per-arm MEDIAN over {NPASS} passes ===")
                for label in ITEMS:
                    if label in med:
                        m = med[label]
                        print(f"{label:12s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS))
                base = med.get("echo_full")
                if base:
                    for label in ["entropy_v4", "entropy_v2"]:
                        if label in med:
                            a = med[label]
                            dt = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                            dm = 100 * (a["mat"] - base["mat"]) / base["mat"]
                            print(f"  {label:12s} vs echo_full: throughput={dt:+.2f}%  mat={dm:+.2f}%")
                print()

        print("\n=== SUMMARY: edge vs echo_full ===")
        print(f"{'n':>4} {'rate':>5} {'arm':12s} {'tput_diff':>10} {'mat_diff':>9}")
        for n in NS:
            for rate in RATES:
                med = all_med.get((n, rate), {})
                if "echo_full" not in med:
                    continue
                base = med["echo_full"]
                for label in ["entropy_v4", "entropy_v2"]:
                    if label not in med:
                        continue
                    a = med[label]
                    dt = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                    dm = 100 * (a["mat"] - base["mat"]) / base["mat"]
                    print(f"{n:4d} {rate:5d} {label:12s} {dt:+9.2f}% {dm:+8.2f}%")


asyncio.run(main())
