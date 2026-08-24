#!/usr/bin/env python3
"""Utilization = accept_len / depth_reached for the 5 arms compared in
diag_v8_v9_vs_static_by_bin.py (echo_full_bd7/8/9, entropy_v8, entropy_v9).

Same question as diag_utilization_llama31_gsm8k.py asked for entropy_v6:
entropy_v8/v9's MAT edge in specific bins could come from (a) genuinely
better per-depth efficiency, or (b) simply being handed more depth budget
on those bins (entropy_v8/v9 select bd9 below h=1.428). utilization
disentangles the two.

Requires FEATURE_LOG=1 at server boot. Uses the same pooled prompt set
(all 15 entropy bins flattened) so the utilization numbers are measured
on the same distribution the by-bin sweep used, at n=16/rate=0 (true
burst) -- same scope as every prior run in this series.
"""
import asyncio, json, os, statistics, sys

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
FEATURE_LOG_PATH = "/home/ubuntu/sglang_work/feature_log.jsonl"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
MT = 256

V8_LOW_CUT = 1.428
V8_HIGH_CUT = 1.607
V8_BD_LOW = 9
V8_BD_MID = 8
V8_BD_HIGH = 7

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_15.json")) as f:
    BINS = json.load(f)
POOL = [p for b in BINS for p in b["prompts"]]

ECHO_BDS = [7, 8, 9]
ARMS = [f"echo_full_bd{bd}" for bd in ECHO_BDS] + ["entropy_v8", "entropy_v9"]


def gate_mode_for(label):
    if label in ("entropy_v8", "entropy_v9"):
        return label
    return "echo_full"


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label in ("entropy_v8", "entropy_v9"):
        base["mode"] = label
        base["budget_depth"] = 8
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
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        return await r.json()


def truncate_log():
    open(FEATURE_LOG_PATH, "w").close()


def read_rows_for_mode(mode, min_line=0):
    rows = []
    with open(FEATURE_LOG_PATH) as f:
        for i, line in enumerate(f):
            if i < min_line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("mode") == mode:
                rows.append(d)
    return rows


async def run_arm(s, label, n, mt, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    import random
    rng = random.Random(seed + 5000)
    warm_prompts = [POOL[rng.randrange(len(POOL))] for _ in range(max(4, n // 4))]
    await asyncio.gather(*[one(s, p, min(24, mt)) for p in warm_prompts], return_exceptions=True)
    await flush(s)

    with open(FEATURE_LOG_PATH) as f:
        start_line = sum(1 for _ in f)

    rng2 = random.Random(seed)
    prompts = [POOL[rng2.randrange(len(POOL))] for _ in range(n)]
    results = await asyncio.gather(*[one(s, p, mt) for p in prompts], return_exceptions=True)
    ok = sum(1 for r in results if not isinstance(r, Exception))
    fail = n - ok

    rows = read_rows_for_mode(gate_mode_for(label), min_line=start_line)
    if fail:
        print(f"  WARNING: {fail}/{n} requests failed client-side for {label}", flush=True)
    return rows, fail


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        truncate_log()
        set_arm("echo_full_bd8"); await asyncio.sleep(0.5); await flush(s)

        NPASS = 3
        summary = {}
        for label in ARMS:
            all_rows = []
            total_fail = 0
            for p_idx in range(NPASS):
                seed = hash((label, p_idx)) % 100000
                rows, fail = await run_arm(s, label, N, MT, seed=seed)
                all_rows.extend(rows)
                total_fail += fail
            if not all_rows:
                print(f"{label}: NO ROWS CAPTURED (fail={total_fail})")
                continue
            total_accept = sum(r["accept_len"] for r in all_rows)
            total_depth = sum(r["depth_reached"] for r in all_rows)
            mat = total_accept / len(all_rows)
            mean_depth = total_depth / len(all_rows)
            utilization = total_accept / total_depth if total_depth else float("nan")
            per_row_util = [r["accept_len"] / r["depth_reached"] for r in all_rows if r["depth_reached"] > 0]
            summary[label] = {
                "n_rows": len(all_rows), "fail": total_fail, "mat": mat,
                "mean_depth_reached": mean_depth, "utilization_sum": utilization,
                "utilization_mean": statistics.mean(per_row_util),
                "median_depth_reached": statistics.median(r["depth_reached"] for r in all_rows),
            }
            print(f"\n=== {label} (n_rows={len(all_rows)}, fail={total_fail}) ===", flush=True)
            print(f"  MAT (accept_len mean)     : {mat:.4f}", flush=True)
            print(f"  mean depth_reached        : {mean_depth:.4f}", flush=True)
            print(f"  utilization = sum(accept)/sum(depth) : {utilization:.4f}", flush=True)
            print(f"  utilization = mean(per-row ratio)    : {statistics.mean(per_row_util):.4f}", flush=True)
            print(f"  median depth_reached      : {statistics.median(r['depth_reached'] for r in all_rows):.2f}", flush=True)

        print("\n=== SUMMARY: utilization across 5 arms ===", flush=True)
        print(f"{'arm':16s} {'MAT':>8} {'mean_depth':>11} {'util_sum':>9} {'util_mean':>10}", flush=True)
        for label in ARMS:
            if label in summary:
                m = summary[label]
                print(f"{label:16s} {m['mat']:8.4f} {m['mean_depth_reached']:11.4f} "
                      f"{m['utilization_sum']:9.4f} {m['utilization_mean']:10.4f}", flush=True)

        with open(os.path.join(ROOT, "results", "utilization_v8_v9_vs_static.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("\nsaved to results/utilization_v8_v9_vs_static.json", flush=True)


asyncio.run(main())
