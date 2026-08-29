#!/usr/bin/env python3
"""No-spec companion to adhoc_qwen_humaneval_n64_3groups.py -- same 3
groups (seed=101, NUM_GROUPS=3, N=64), genuine no-spec decoding against
the no-spec Qwen server (launch_server_qwen3_8b_nospec.sh).
"""
import asyncio
import json
import os
import statistics
import time

import aiohttp

MT = 64
N = 64
N_CONCURRENT = 64
NPASS = 3
URL = "http://127.0.0.1:30000/generate"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")) as f:
    ALL_PROMPTS = json.load(f)

import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
NUM_GROUPS = 3
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]


async def flush(s):
    for attempt in range(60):
        async with s.post("http://127.0.0.1:30000/flush_cache") as r:
            ok = r.status == 200
            await r.text()
        if ok:
            break
        if attempt == 9:
            print(f"  [flush] still waiting for pending requests to drain after 10s...", flush=True)
        await asyncio.sleep(2.0)
    else:
        print(f"  [flush] WARNING: flush_cache never returned 200 after 120s -- proceeding anyway", flush=True)
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "e2e": meta.get("e2e_latency"),
            "ntok": meta.get("completion_tokens", 0)}


async def one_pass(s, prompts):
    await flush(s)
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, MT) for p in prompts], return_exceptions=True)
    wall = time.monotonic() - t0

    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return {"error": "all requests failed", "fail": fail}

    tot = sum(r["ntok"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]

    return {
        "fail": fail,
        "throughput": tot / wall,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
    }


async def measure(s, prompts):
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, MT)) for p in prompts], return_exceptions=True)
    await flush(s)

    passes = []
    for p_idx in range(NPASS):
        r = await one_pass(s, prompts)
        if "error" in r:
            return r
        passes.append(r)

    def med(key):
        vals = [p[key] for p in passes if p.get(key) is not None]
        return statistics.median(vals) if vals else None

    return {
        "fail": sum(p["fail"] for p in passes),
        "throughput": med("throughput"),
        "e2e_p50": med("e2e_p50"),
    }


async def main():
    conn = aiohttp.TCPConnector(limit=128)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for gi, idxs in enumerate(GROUPS):
            prompts = [ALL_PROMPTS[i] for i in idxs[:N_CONCURRENT]]
            print(f"\n=== group {gi} (prompt idxs {idxs[:4]}..., using first {N_CONCURRENT}) === [nospec]", flush=True)
            for attempt in range(3):
                try:
                    r = await measure(s, prompts)
                    break
                except aiohttp.ClientConnectionError as e:
                    print(f"  nospec connection error (attempt {attempt+1}/3): {e} -- retrying", flush=True)
                    await asyncio.sleep(5.0)
            else:
                r = {"error": "server disconnected after 3 retries"}
            all_results[gi] = r
            if "error" in r:
                print(f"  nospec ERROR: {r['error']}", flush=True)
            else:
                print(f"  nospec               tput={r['throughput']:7.2f} tok/s  e2e_p50={r['e2e_p50']*1000:7.1f}ms  "
                      f"fail={r['fail']}", flush=True)

            partial_path = os.path.join(ROOT, "results", "adhoc_qwen_humaneval_n64_3groups_nospec.json")
            with open(partial_path, "w") as pf:
                json.dump({"groups": GROUPS, "results": all_results}, pf, indent=2)

    out_path = os.path.join(ROOT, "results", "adhoc_qwen_humaneval_n64_3groups_nospec.json")
    with open(out_path, "w") as f:
        json.dump({"groups": GROUPS, "results": all_results}, f, indent=2)
    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
