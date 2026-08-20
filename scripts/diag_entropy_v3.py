#!/usr/bin/env python3
"""entropy_v3 vs entropy_v2 (tuned) vs echo_full.

entropy_v3 acts at GENERATION time, not row-survival time (unlike v1/v2,
which only ever filter already-generated rows post-hoc). Before each depth's
select_top_k_tokens call, a row whose entropy over its OWN freshly-sampled
topk distribution is already low (confident) has its non-top1 candidate
columns suppressed, so select_top_k_tokens' own global top-k re-selection
naturally starves that row's redundant branches and gives the reclaimed
width to rows that were actually uncertain. Row-survival selection itself is
UNCHANGED from echo_full (same tau/revival rule) -- isolating width-
narrowing as the one new variable, so any measured difference vs echo_full
is attributable to this mechanism alone, not a confounded new selection rule
too. See sglang_budget_gate.py's entropy_v3 docstring for the full mechanism
and why this is scoped down from true per-row dynamic topk (ragged tensors,
out of scope).

entropy_v2 here uses the TUNED floor (-1.5, from
scripts/diag_entropy_v2_floor_sweep.py -- the initial -1.0 calibration guess
was too aggressive).

priced_v2 deliberately omitted here -- its numbers are already well
established from earlier runs tonight (revival_scale=0.10 validation);
this run focuses GPU time on the two entropy arms actually being tested.

Three arms, n=[64,128] x rate=[4,8,16], NPASS=5 medians -- same grid as
diag_entropy_v1.py / diag_entropy_v2.py for direct comparability.
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["entropy_v3", "entropy_v2", "echo_full"]
NS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["64", "128"])]
RATES = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["4", "8", "16"])]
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
    if label == "entropy_v3":
        base["mode"] = "entropy_v3"
        base["entropy_v3_h_threshold"] = 0.5
        base["entropy_v3_suppress_scale"] = 0.01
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
                    for label in ["entropy_v3", "entropy_v2"]:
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
                for label in ["entropy_v3", "entropy_v2"]:
                    if label not in med:
                        continue
                    a = med[label]
                    dt = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                    dm = 100 * (a["mat"] - base["mat"]) / base["mat"]
                    print(f"{n:4d} {rate:5d} {label:12s} {dt:+9.2f}% {dm:+8.2f}%")


asyncio.run(main())
