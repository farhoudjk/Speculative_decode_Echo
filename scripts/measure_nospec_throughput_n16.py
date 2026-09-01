#!/usr/bin/env python3
"""Measure REAL no-spec (plain decode, no draft model) throughput at n=16,
same prompt pool as the 45-bin entropy sweeps, to correct a wrong baseline
figure (688.74 tok/s) that was carried over from an earlier session summary
without a verifiable source in this repo's actual data -- grep confirmed
that number appears nowhere in results/. Needed before entropy_gate's
h_cutoff/ceiling analysis can be trusted: comparing spec against SGLang's
own internal trivial-verify path (steps=0) understates the real speedup
of true no-spec decoding, since the trivial-verify path still pays most
of the speculative machinery's per-step bookkeeping overhead.

Run against launch_server_llama31_nospec.sh (no --speculative-algorithm,
no draft model loaded at all).
"""
import asyncio, json, os, statistics, time

import aiohttp

URL = "http://127.0.0.1:30000/generate"
N = 16
MT = 256
NPASS = 8

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_45.json")) as f:
    BINS = json.load(f)
POOL = [p for b in BINS for p in b["prompts"]]


async def one(s, prompt, mt):
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "ntok": meta.get("completion_tokens", 0)}


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def run_pass(s, seed):
    import random
    rng = random.Random(seed)
    picks = [POOL[rng.randrange(len(POOL))] for _ in range(N)]
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, MT) for p in picks], return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    tot = sum(r["ntok"] for r in ok)
    return {"throughput": tot / wall, "fail": fail}


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await flush(s)
        await run_pass(s, seed=999)  # discarded warmup
        await flush(s)

        tputs = []
        for p_idx in range(NPASS):
            r = await run_pass(s, seed=12345 + p_idx * 977)
            tputs.append(r["throughput"])
            print(f"[pass {p_idx}] throughput={r['throughput']:.2f} tok/s fail={r['fail']}", flush=True)

        median_tput = statistics.median(tputs)
        mean_tput = statistics.mean(tputs)
        print(f"\n=== REAL no-spec throughput at n={N}: median={median_tput:.2f} tok/s, mean={mean_tput:.2f} tok/s ===", flush=True)

        with open(os.path.join(ROOT, "results", "nospec_throughput_n16.json"), "w") as f:
            json.dump({"n": N, "tputs": tputs, "median": median_tput, "mean": mean_tput}, f, indent=2)


asyncio.run(main())
