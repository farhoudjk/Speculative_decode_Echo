#!/usr/bin/env python3
"""Does entropy_v6 do something echo_full at any FIXED budget_depth can't --
or is its edge just "gets to spend more budget than echo_full's old bd=4
strawman"? This is the fair-comparison follow-up to the K_max saturation
calibration (scripts/calibrate_kmax_saturation.py), which found the real
hardware ceiling is budget_depth~8, not 4.

Compares echo_full at budget_depth in {7,8,9,10} (bracketing the real
ceiling) against entropy_v6 RECENTERED on that ceiling (base budget_depth=8,
entropy_v6_depth_min_scale=0.75, entropy_v6_depth_max_scale=1.25 -- a
narrower range than the old 0.6-1.5x, since that was tuned around the wrong
base=4 and would swing entropy_v6 down to depth 4.8, below where MAT even
starts climbing meaningfully per the saturation sweep), across three
DIFFICULTY TIERS built from real measured per-prompt draft entropy
(results/difficulty_tiers.json, results/difficulty_tier_prompts.json --
see scripts/calibrate_prompt_difficulty.py for how prompts were tiered by
their own full-generation mean h_mean, pooled across GSM8K/HumanEval/Alpaca).

entropy_v6_h_ref is set to 1.4847, this calibration's pooled median h_mean
(NOT the earlier 1.5914 from a different methodology/mt -- see
calibrate_prompt_difficulty.py's v1-vs-v2 correction).

The real test: if entropy_v6 is doing something genuinely different from
"just get more budget," it should beat the BEST fixed echo_full(bd) on the
hard tier (where dynamic reallocation toward width should help) AND roughly
match or lag only slightly on the easy tier (where a deep fixed budget
already does the job and dynamic scaling down doesn't help). If entropy_v6
is simply "echo_full with extra budget," it will track whichever fixed bd
happens to be closest to its own dynamically-chosen depth for that tier,
with no distinctive edge on hard batches specifically.

n=16, rate=0 (true burst) only -- matches the K_max calibration's own
scope, per user request to start narrow before expanding.
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
N = 16
RATE = 0
MT = 256
ENTROPY_V6_H_REF = 1.4847

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "difficulty_tier_prompts.json")) as f:
    TIER_PROMPTS = json.load(f)

TIERS = ["easy", "normal", "hard"]
ECHO_BDS = [7, 8, 9, 10]
ARMS = [f"echo_full_bd{bd}" for bd in ECHO_BDS] + ["entropy_v6"]


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_v6":
        base["mode"] = "entropy_v6"
        base["budget_depth"] = 8
        base["entropy_v6_h_ref"] = ENTROPY_V6_H_REF
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.75
        base["entropy_v6_depth_max_scale"] = 1.25
    else:
        bd = int(label.split("bd")[1])
        base["mode"] = "echo_full"
        base["budget_depth"] = bd
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "e2e": meta.get("e2e_latency"),
            "ntok": meta.get("completion_tokens", 0), "verify": meta.get("spec_verify_ct", 0)}


async def run_cell(s, prompts, mt, seed):
    import random
    rng = random.Random(seed)
    picks = [prompts[rng.randrange(len(prompts))] for _ in range(N)]
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt) for p in picks], return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    return {"fail": fail, "throughput": tot / wall,
            "mat": tot / ver if ver else None,
            "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None}


async def measure(s, label, prompts, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, prompts, min(24, MT), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, prompts, MT, seed)


def orders_for(items, p_idx):
    rot = p_idx % len(items)
    return items[rot:] + items[:rot]


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("echo_full_bd8"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, TIER_PROMPTS["normal"], 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput", "e2e_p50"]
        all_med = {}

        for tier in TIERS:
            prompts = TIER_PROMPTS[tier]
            pass_results = {}
            for p_idx in range(NPASS):
                order = orders_for(ARMS, p_idx)
                for label in order:
                    seed = hash((tier, label)) % 100000 + p_idx * 251
                    r = await measure(s, label, prompts, seed=seed)
                    pass_results[(label, p_idx)] = r
                    if r:
                        print(f"[{tier:6s} pass{p_idx}] {label:16s} MAT={r['mat']:.4f} "
                              f"tput={r['throughput']:7.2f} e2e_p50={r['e2e_p50']*1000:7.1f}ms "
                              f"fail={r['fail']}", flush=True)
                    else:
                        print(f"[{tier:6s} pass{p_idx}] {label:16s} FAILED", flush=True)

            med = {}
            for label in ARMS:
                rs = [pass_results.get((label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) >= 2:
                    med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
            all_med[tier] = med

            print(f"\n=== {tier} tier: per-arm MEDIAN over {NPASS} passes (n={N}, rate={RATE}) ===", flush=True)
            for label in ARMS:
                if label in med:
                    m = med[label]
                    print(f"  {label:16s} MAT={m['mat']:.4f} tput={m['throughput']:7.2f} "
                          f"e2e_p50={m['e2e_p50']*1000:7.1f}ms", flush=True)
            print(flush=True)

        print("\n=== FULL SUMMARY: tiered difficulty vs budget_depth (n=16, rate=0) ===", flush=True)
        for tier in TIERS:
            print(f"\n-- {tier} --", flush=True)
            header = f"{'arm':16s} {'MAT':>8} {'tput':>8} {'e2e_p50':>9}"
            print(header, flush=True)
            for label in ARMS:
                m = all_med.get(tier, {}).get(label)
                if m:
                    print(f"{label:16s} {m['mat']:8.3f} {m['throughput']:8.2f} {m['e2e_p50']*1000:9.1f}", flush=True)
                else:
                    print(f"{label:16s} -- FAILED --", flush=True)


asyncio.run(main())
