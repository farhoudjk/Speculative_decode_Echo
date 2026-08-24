#!/usr/bin/env python3
"""Threshold-based follow-up after BOTH continuous-formula directions
failed: entropy_v6's original direction (low-entropy-deeper) matched only
7/15 bins against the real per-bin winners; reversing it (entropy_v6_
reversed=True, entropy_v6/v7 "recal") matched 10/15 on the theoretical fit
but then LOST every one of the first 7 bins measured live (worse than the
original 4/15 wins) -- the continuous linear formula doesn't capture
whatever real structure exists, likely because MAT/throughput differences
between bd7/8/9 are small (~2-6%) and noisy at this sample size (12-13
prompts/bin, 5 passes), so a smooth curve just interpolates through noise.

entropy_v8/entropy_v9: DISCRETE threshold selection instead -- explicit
user request. Cuts at the real 15-bin tercile boundaries (h_mean=1.428,
1.607). Direction is the OPPOSITE of entropy_v6's original assumption,
per explicit user instruction: low entropy -> bd9 (deepest), medium -> bd8,
high entropy -> bd7 (shallowest). entropy_v8 uses echo_full's plain
row-survival rule (same relationship entropy_v6 has to echo_full);
entropy_v9 uses entropy_v2's score-based row selection on top of the same
threshold depth choice (same relationship entropy_v7 has to entropy_v6).

Same 15 real entropy bins (results/entropy_bins_15.json), n=16, rate=0
(true burst) scope as every prior run in this series.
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
V8_LOW_CUT = 1.428
V8_HIGH_CUT = 1.607
V8_BD_LOW = 9
V8_BD_MID = 8
V8_BD_HIGH = 7

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_15.json")) as f:
    BINS = json.load(f)

ECHO_BDS = [7, 8, 9]
ARMS = [f"echo_full_bd{bd}" for bd in ECHO_BDS] + ["entropy_v8", "entropy_v9"]


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label in ("entropy_v8", "entropy_v9"):
        base["mode"] = label
        base["budget_depth"] = 8  # unused by v8/v9's effective_budget_depth branch, kept for from_dict completeness
        base["entropy_v8_low_cut"] = V8_LOW_CUT
        base["entropy_v8_high_cut"] = V8_HIGH_CUT
        base["entropy_v8_bd_low"] = V8_BD_LOW
        base["entropy_v8_bd_mid"] = V8_BD_MID
        base["entropy_v8_bd_high"] = V8_BD_HIGH
        if label == "entropy_v9":
            base["entropy_lambda"] = 0.2
            base["entropy_score_floor"] = -1.5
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
        await run_cell(s, BINS[7]["prompts"], 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput", "e2e_p50"]
        all_med = {}

        for b in BINS:
            bin_idx = b["bin_idx"]
            prompts = b["prompts"]
            pass_results = {}
            for p_idx in range(NPASS):
                order = orders_for(ARMS, p_idx)
                for label in order:
                    seed = hash((bin_idx, label)) % 100000 + p_idx * 251
                    r = await measure(s, label, prompts, seed=seed)
                    pass_results[(label, p_idx)] = r
                    if r:
                        print(f"[bin{bin_idx:2d} h={b['h_mean_mean']:.3f} pass{p_idx}] {label:16s} "
                              f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                              f"e2e_p50={r['e2e_p50']*1000:7.1f}ms fail={r['fail']}", flush=True)
                    else:
                        print(f"[bin{bin_idx:2d} pass{p_idx}] {label:16s} FAILED", flush=True)

            med = {}
            for label in ARMS:
                rs = [pass_results.get((label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) >= 2:
                    med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
            all_med[bin_idx] = med

            best_mat_arm = max(med, key=lambda a: med[a]["mat"]) if med else None
            print(f"\n=== bin {bin_idx} (h_mean~{b['h_mean_mean']:.3f}) MEDIAN over {NPASS} passes, "
                  f"best MAT arm: {best_mat_arm} ===", flush=True)
            for label in ARMS:
                if label in med:
                    m = med[label]
                    print(f"  {label:16s} MAT={m['mat']:.4f} tput={m['throughput']:7.2f} "
                          f"e2e_p50={m['e2e_p50']*1000:7.1f}ms", flush=True)
            print(flush=True)

        print("\n=== FULL SUMMARY: entropy_v9 vs entropy_v8 (threshold-based) vs static echo_full(7,8,9) across 15 entropy bins (n=16, rate=0) ===", flush=True)
        header = f"{'bin':>3} {'h_mean':>7} " + " ".join(f"{a:>16s}" for a in ARMS)
        print(header, flush=True)
        for b in BINS:
            bin_idx = b["bin_idx"]
            m = all_med.get(bin_idx, {})
            row = f"{bin_idx:3d} {b['h_mean_mean']:7.3f} "
            row += " ".join(f"{m[a]['mat']:16.3f}" if a in m else f"{'--':>16s}" for a in ARMS)
            print(row, flush=True)

        # save structured results for downstream charting
        out = {"bins": [{"bin_idx": b["bin_idx"], "h_mean_mean": b["h_mean_mean"],
                          "results": all_med.get(b["bin_idx"], {})} for b in BINS]}
        with open(os.path.join(ROOT, "results", "entropy_v8_v9_vs_static_by_bin.json"), "w") as f:
            json.dump(out, f, indent=2)
        print("\nsaved to results/entropy_v8_v9_vs_static_by_bin.json", flush=True)


asyncio.run(main())
