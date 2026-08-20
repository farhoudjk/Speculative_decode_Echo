#!/usr/bin/env python3
"""Fire a batch of uniform-mode requests across all three prompt pools to
populate FEATURE_LOG with real draft-time entropy readings, for computing a
model-specific entropy_v6_h_ref (median h_mean) -- same methodology as the
original Qwen3 calibration (h_ref=1.372, from results/feature_log_uniform.jsonl,
n=14738). Model-agnostic: works against whatever server is currently running,
as long as it was launched with FEATURE_LOG=1.
"""
import asyncio, json, os, sys

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
MT = int(sys.argv[2]) if len(sys.argv) > 2 else 128

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOLS = []
for name in ["prompts_alpaca.json", "prompts_humaneval.json", "prompts_gsm8k.json"]:
    with open(os.path.join(ROOT, "prompts", name)) as f:
        POOLS.extend(json.load(f))


def set_uniform():
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05, "mode": "uniform"}
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def one(s, prompt, mt):
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        return await r.json()


async def main():
    set_uniform()
    await asyncio.sleep(0.5)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=64, force_close=True),
                                     timeout=aiohttp.ClientTimeout(total=300)) as s:
        async with s.post("http://127.0.0.1:30000/flush_cache") as r:
            await r.text()
        await asyncio.sleep(1.0)

        import random
        rng = random.Random(42)
        prompts = [POOLS[i % len(POOLS)] for i in rng.sample(range(len(POOLS)), min(N, len(POOLS)))]
        if len(prompts) < N:
            prompts = [POOLS[i % len(POOLS)] for i in range(N)]

        # small waves to avoid overwhelming a single batch; each wave still
        # produces per-depth FEATURE_LOG rows joined against real accept_lens
        wave = 32
        done = 0
        for i in range(0, len(prompts), wave):
            chunk = prompts[i:i + wave]
            results = await asyncio.gather(*[one(s, p, MT) for p in chunk], return_exceptions=True)
            ok = sum(1 for r in results if not isinstance(r, Exception))
            done += ok
            print(f"wave {i//wave}: {ok}/{len(chunk)} ok, total {done}/{len(prompts)}")

    print(f"DONE: {done} requests completed")


asyncio.run(main())
