#!/usr/bin/env python3
"""No-speculative-decoding baseline throughput/e2e_p50 at n=64/rate=8, GSM8K
-- for computing real speedup = spec_throughput(budget_depth) /
baseline_throughput for each budget_depth point in
scripts/calibrate_kmax_saturation.py's sweep. Run against a server booted
via launch_server_llama31_nospec.sh (no --speculative-algorithm, no draft
model) -- there's no /generate response field indicating spec mode; this
script doesn't touch budget_control.json since there's no gate at all
without EAGLE3 active.

Same measurement methodology (NPASS=5, discarded warmup, same seed
scheme) as calibrate_kmax_saturation.py so the two are directly
comparable -- same n/rate/mt, same prompt pool, only the presence/absence
of speculative decoding differs.
"""
import asyncio, json, os, statistics, time

import aiohttp

URL = "http://127.0.0.1:30000/generate"
NPASS = 5
N = 32
RATE = 16
MT = 256

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_gsm8k.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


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
    return {"wall": wall, "e2e": meta.get("e2e_latency"), "ntok": meta.get("completion_tokens", 0)}


async def run_cell(s, n, rate, mt, seed):
    rng = __import__("random").Random(seed)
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
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    return {"fail": fail, "throughput": tot / wall,
            "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None}


async def measure(s, n, rate, mt, seed):
    await flush(s)
    await run_cell(s, max(4, n // 4), rate, min(24, mt), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, n, rate, mt, seed)


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        results = []
        for p_idx in range(NPASS):
            r = await measure(s, N, RATE, MT, seed=9000 + p_idx * 251)
            if r:
                results.append(r)
                print(f"[pass{p_idx}] throughput={r['throughput']:7.2f} "
                      f"e2e_p50={r['e2e_p50']*1000:7.1f}ms fail={r['fail']}", flush=True)
            else:
                print(f"[pass{p_idx}] FAILED", flush=True)

        if len(results) >= 2:
            med_tput = statistics.median(r["throughput"] for r in results)
            med_e2e = statistics.median(r["e2e_p50"] for r in results)
            print(f"\n=== NO-SPEC BASELINE MEDIAN over {len(results)} passes (n={N}, rate={RATE}) ===", flush=True)
            print(f"  throughput={med_tput:.2f}  e2e_p50={med_e2e*1000:.1f}ms", flush=True)


asyncio.run(main())
