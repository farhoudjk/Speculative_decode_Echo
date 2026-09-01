#!/usr/bin/env python3
"""Fires real concurrent traffic in uniform mode to collect tau calibration
data (per-row confidence at depths 0/2/4, joined with accept_len, via the
tau_calib.jsonl sentinel-file mechanism added to eagle_worker_v2.patched.py).

Mixes HumanEval/GSM8K/Alpaca (per ENTROPY_CALIBRATION_METHOD.md's own
"mix datasets... so the reference value isn't biased toward one domain's
profile" convention), real N=16 concurrent batches (not serial single
requests -- serial firing was confirmed elsewhere in this project to
distort similar batch-level statistics).
"""
import asyncio
import json
import os
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
N_CONCURRENT = 16
ROUNDS = 8  # concurrent-batch rounds per dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = {
    "humaneval": ("prompts_humaneval.json", 64),
    "gsm8k": ("prompts_gsm8k.json", 256),
    "alpaca": ("prompts_alpaca.json", 256),
}


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        await r.json()


async def main():
    _write({"tau": "0:0.725,2:0.124,4:0.011", "mvss_quantile": 0.5,
             "tau_floor": 0.02, "floor_scale": 0.05, "mode": "uniform", "budget_depth": 8})
    await asyncio.sleep(0.5)

    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=600)) as s:
        for name, (fname, mt) in DATASETS.items():
            with open(os.path.join(ROOT, "prompts", fname)) as f:
                prompts = json.load(f)
            import random
            rng = random.Random(202)
            pool = list(range(len(prompts)))
            rng.shuffle(pool)
            print(f"=== {name} (mt={mt}) ===", flush=True)
            for r in range(ROUNDS):
                batch = [prompts[i] for i in pool[r * N_CONCURRENT:(r + 1) * N_CONCURRENT]]
                if len(batch) < N_CONCURRENT:
                    break
                await flush(s)
                t0 = time.monotonic()
                await asyncio.gather(*[one(s, p, mt) for p in batch])
                print(f"  round {r}: {time.monotonic()-t0:.1f}s", flush=True)

    print("done", flush=True)


asyncio.run(main())
