#!/usr/bin/env python3
"""entropy_v2 vs priced_v2 vs echo_full.

entropy_v2 fixes entropy_v1's measured-inert pruning rule. entropy_v1 scored
paths by (log(confidence) - entropy_lambda*entropy_sum)/depth but only used
that score to rank contested rows under the hard budget cap -- actual
selection was tau_ratio (keep iff step_top1 >= tau_ratio * this step's
BATCH-MAX step_top1), which scripts/diag_entropy_full_scaling.py showed was
essentially inert at n=128 (pass_rate=1.000 at every depth measured via
GATE_DEBUG_STATS): with 128 concurrent rows, someone is almost always
near-certain, so 10% of that max is too low a bar to cut anything.

entropy_v2 drops tau_ratio entirely and makes `score` the actual keep/cut
rule via an ABSOLUTE floor (entropy_score_floor, default -1.5 after sweeping
-1.0/-1.5/-2.0/-2.5/-3.0 -- see scripts/diag_entropy_v2_floor_sweep.py; the
initial -1.0 calibration guess was too aggressive, -2.40%/-2.03% vs
echo_full, while -1.5 is +0.84% MAT at ~flat throughput), calibrated
from a real measured correlation between draft-time entropy and target-model
acceptance (results/feature_log_uniform.jsonl, n=14738, r=-0.478) --
see sglang_budget_gate.py's entropy_v2 docstring for the calibration detail.
An absolute floor can't wash out at batch scale the way a relative-to-
batch-max rule does.

No revival, same as entropy_v1 -- the floor is the only selection rule
besides the shared hard budget cap.

Three arms, n=[64,128] x rate=[4,8,16], NPASS=5 medians -- same grid as
diag_entropy_v1.py / diag_revival_scale010_validate.py for direct
comparability against both the entropy_v1 result and priced_v2's tuned
revival_scale=0.10 result.
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["entropy_v2", "priced_v2", "echo_full"]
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
    if label == "entropy_v2":
        base["mode"] = "entropy_v2"
        base["entropy_lambda"] = 0.20
        base["entropy_score_floor"] = -1.5
    elif label == "priced_v2":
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
                if "entropy_v2" in med and "echo_full" in med:
                    a, b = med["entropy_v2"], med["echo_full"]
                    dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                    dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                    print(f"  entropy_v2 vs echo_full: throughput={dt:+.2f}%  mat={dm:+.2f}%")
                if "priced_v2" in med and "echo_full" in med:
                    a, b = med["priced_v2"], med["echo_full"]
                    dt = 100 * (a["throughput"] - b["throughput"]) / b["throughput"]
                    dm = 100 * (a["mat"] - b["mat"]) / b["mat"]
                    print(f"  priced_v2 vs echo_full:  throughput={dt:+.2f}%  mat={dm:+.2f}%")
                print()

        print("\n=== SUMMARY: entropy_v2 and priced_v2 edge vs echo_full ===")
        print(f"{'n':>4} {'rate':>5} {'arm':12s} {'tput_diff':>10} {'mat_diff':>9}")
        for n in NS:
            for rate in RATES:
                med = all_med.get((n, rate), {})
                if "echo_full" not in med:
                    continue
                base = med["echo_full"]
                for label in ["entropy_v2", "priced_v2"]:
                    if label not in med:
                        continue
                    a = med[label]
                    dt = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                    dm = 100 * (a["mat"] - base["mat"]) / base["mat"]
                    print(f"{n:4d} {rate:5d} {label:12s} {dt:+9.2f}% {dm:+8.2f}%")


asyncio.run(main())
