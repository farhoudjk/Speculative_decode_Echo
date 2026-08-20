#!/usr/bin/env python3
"""Fire a single n=256, rate=0 (all-at-once burst) HumanEval request batch
at echo_full -- the single most memory-demanding cell in the sweep grid
(largest batch, no Poisson stagger to let requests finish before more
arrive). Used to probe whether a given --mem-fraction-static survives the
worst case, not to gather real metrics.
"""
import asyncio, json, os, sys

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm():
    base = {"budget_depth": 4, "tau": "0:0.725,2:0.124,4:0.011",
            "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05,
            "mode": "echo_full"}
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def one(s, prompt, mt):
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        return await r.json()


async def main():
    set_arm()
    await asyncio.sleep(0.3)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    mt = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    prompts = [POOL[i % len(POOL)] for i in range(n)]
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=300)) as s:
        results = await asyncio.gather(*[one(s, p, mt) for p in prompts], return_exceptions=True)
    ok = sum(1 for r in results if not isinstance(r, Exception) and "meta_info" in r)
    fail = len(results) - ok
    print(f"PROBE_RESULT n={n} mt={mt} ok={ok} fail={fail}")
    if fail:
        for r in results:
            if isinstance(r, Exception):
                print("  exception:", repr(r))
                break


asyncio.run(main())
