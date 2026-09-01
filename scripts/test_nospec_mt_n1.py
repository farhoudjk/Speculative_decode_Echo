#!/usr/bin/env python3
"""No-spec baseline companion to test_v5_window_vs_depth3_mt1024_gsm8k_n1.py:
same N=1, same seed=101 group construction, same prompt pool, but plain
no-spec decoding (requires launch_server_llama31_nospec.sh -- no draft
model loaded at all).

Usage: --dataset {gsm8k,humaneval} --mt <max_new_tokens>
"""
import argparse
import asyncio
import json
import os
import statistics
import time

import aiohttp

URL = "http://127.0.0.1:30000/generate"
NPASS = 3
NUM_GROUPS = 10
N = 16               # group CONTENT size, matches the project's N<=16 convention
N_CONCURRENT = 1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_FILES = {
    "gsm8k": "prompts_gsm8k.json",
    "humaneval": "prompts_humaneval.json",
}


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
            "ntok": meta.get("completion_tokens", 0)}


async def one_pass(s, prompts, mt):
    await flush(s)
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt) for p in prompts], return_exceptions=True)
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


async def measure(s, prompts, mt):
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, mt)) for p in prompts], return_exceptions=True)
    await flush(s)

    passes = []
    for p_idx in range(NPASS):
        r = await one_pass(s, prompts, mt)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gsm8k", "humaneval"], required=True)
    parser.add_argument("--mt", type=int, required=True)
    args = parser.parse_args()

    with open(os.path.join(ROOT, "prompts", DATASET_FILES[args.dataset])) as f:
        all_prompts = json.load(f)

    import random as _random
    _rng = _random.Random(101)
    _pool = list(range(len(all_prompts)))
    _rng.shuffle(_pool)
    groups = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

    out_path = os.path.join(ROOT, "results", f"nospec_mt{args.mt}_{args.dataset}_n1.json")
    conn = aiohttp.TCPConnector(limit=64)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for gi, idxs in enumerate(groups):
            prompts = [all_prompts[i] for i in idxs[:N_CONCURRENT]]
            for attempt in range(3):
                try:
                    r = await measure(s, prompts, args.mt)
                    break
                except aiohttp.ClientConnectionError as e:
                    print(f"group {gi} connection error (attempt {attempt+1}/3): {e} -- retrying", flush=True)
                    await asyncio.sleep(5.0)
            else:
                r = {"error": "server disconnected after 3 retries"}
            all_results[gi] = r
            if "error" in r:
                print(f"group {gi}  ERROR: {r['error']}", flush=True)
            else:
                print(f"group {gi}  tput={r['throughput']:7.2f} tok/s  "
                      f"e2e_p50={r['e2e_p50']*1000:8.1f}ms  fail={r['fail']}", flush=True)
            with open(out_path, "w") as f:
                json.dump({"groups": groups, "results": all_results}, f, indent=2)

    print(f"\nsaved to {out_path}", flush=True)


asyncio.run(main())
