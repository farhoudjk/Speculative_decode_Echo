#!/usr/bin/env python3
"""Populate gate_debug_stats.json with REAL per-policy kept-row counts
(mask.sum() actually computed inside select(), not the server's fake
spec_num_proposed_drafts formula). humaneval, priced_scaled_full vs
echo_full, n=128, 3 passes, mt=256 -- same conditions as the diagnostic
that motivated this, just needs the server launched with GATE_DEBUG_STATS=1.
"""
import asyncio, json, os, time
import aiohttp

CTRL = "/home/farhoud/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
ITEMS = ["priced_scaled_full", "echo_full"]
N = 128
NPASS = 3
MT = 256

with open("/home/farhoud/sglang_work/prompts_humaneval.json") as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "priced_scaled_full":
        base["mode"] = "priced_scaled_full"; base["floor_scale"] = 0.05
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
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        await r.json()


async def run_cell(s, n, rate, mt, seed):
    import random
    rng = random.Random(seed)
    delays, t = [], 0.0
    for _ in range(n):
        delays.append(t)
        if rate:
            t += rng.expovariate(rate)
    prompts = [POOL[i % len(POOL)] for i in range(n)]
    await asyncio.gather(*[one(s, p, mt, d) for p, d in zip(prompts, delays)], return_exceptions=True)


async def main():
    rate = 16
    conn = aiohttp.TCPConnector(limit=200, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        for p_idx in range(NPASS):
            order = ITEMS if p_idx % 2 == 0 else list(reversed(ITEMS))
            for label in order:
                set_arm(label)
                await asyncio.sleep(0.3)
                await flush(s)
                t0 = time.monotonic()
                await run_cell(s, N, rate, MT, seed=p_idx * 251 + 7)
                print(f"[pass{p_idx}] {label:19s} done in {time.monotonic()-t0:.1f}s")

asyncio.run(main())
