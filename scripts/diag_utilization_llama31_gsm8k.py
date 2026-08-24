#!/usr/bin/env python3
"""Measure compute utilization = MAT / depth_reached (accepted tokens per
unit of draft depth actually spent) for entropy_v6 vs echo_full on
Llama-3.1-8B / GSM8K.

Motivation: entropy_v6's MAT win could come from two very different places
-- (a) genuinely better per-depth efficiency (getting more accepted tokens
out of the SAME depth spent), or (b) simply spending more depth budget
overall (entropy_v6 scales budget_depth up to 1.5x on easy batches). MAT
alone can't distinguish these. utilization = accept_len / depth_reached
per row can: if entropy_v6's utilization is flat or lower than echo_full's
despite a MAT win, its edge is coming from spending more budget, not from
being more efficient with what it spends.

Requires FEATURE_LOG=1 at server boot (adds accept_len + depth_reached to
every FEATURE_LOG row, already-existing instrumentation -- see
mvss_ext/eagle_worker_v2.patched.py:1343,1823-1832). Uses entropy_v6_h_ref
=1.5914 (Llama-3.1's real calibrated value, results/feature_log_llama31_
calibration.json).

Method: fire N requests per arm against the GSM8K prompt pool at a single
representative n/rate (uniform load, no burst/stagger complexity needed --
utilization is a per-row ratio, not a throughput/latency metric, so it
doesn't depend on batch-level contention the way MAT sweeps' timing does).
Compute utilization as sum(accept_len)/sum(depth_reached) across all rows
for each arm (not mean-of-ratios, to avoid small-depth rows dominating).
"""
import asyncio, json, os, statistics, sys

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
FEATURE_LOG_PATH = "/home/ubuntu/sglang_work/feature_log.jsonl"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
MT = 256

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_gsm8k.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_v6":
        base["mode"] = "entropy_v6"
        base["entropy_v6_h_ref"] = 1.5914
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
    # discarded warmup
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

    rows = read_rows_for_mode(label, min_line=start_line)
    if fail:
        print(f"  WARNING: {fail}/{n} requests failed client-side for {label}", flush=True)
    return rows, fail


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        truncate_log()
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)

        for label in ["echo_full", "entropy_v6"]:
            rows, fail = await run_arm(s, label, N, MT, seed=hash(label) % 100000)
            if not rows:
                print(f"{label}: NO ROWS CAPTURED (fail={fail})")
                continue
            total_accept = sum(r["accept_len"] for r in rows)
            total_depth = sum(r["depth_reached"] for r in rows)
            mat = total_accept / len(rows)
            mean_depth = total_depth / len(rows)
            utilization = total_accept / total_depth if total_depth else float("nan")
            per_row_util = [r["accept_len"] / r["depth_reached"] for r in rows if r["depth_reached"] > 0]
            print(f"\n=== {label} (n_rows={len(rows)}, fail={fail}) ===")
            print(f"  MAT (accept_len mean)     : {mat:.4f}")
            print(f"  mean depth_reached        : {mean_depth:.4f}")
            print(f"  utilization = sum(accept)/sum(depth) : {utilization:.4f}")
            print(f"  utilization = mean(accept_len/depth_reached per row) : {statistics.mean(per_row_util):.4f}")
            print(f"  median depth_reached       : {statistics.median(r['depth_reached'] for r in rows):.2f}")


asyncio.run(main())
