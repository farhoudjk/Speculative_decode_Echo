#!/usr/bin/env python3
"""Empirically check: at max_new_tokens=256, does ANY prompt across the 3
datasets stop early (finish_reason=stop, completion_tokens<256), or does
every single one run to the cap (finish_reason=length)? Samples 15 prompts
per dataset, temperature=0, sequential (not concurrent, so this is a slow
but simple correctness check, not a timing benchmark).
"""
import json, asyncio, aiohttp

DATASETS = {
    "gsm8k": "/home/farhoud/sglang_work/prompts_gsm8k.json",
    "alpaca": "/home/farhoud/sglang_work/prompts_alpaca.json",
    "humaneval": "/home/farhoud/sglang_work/prompts_humaneval.json",
}
URL = "http://127.0.0.1:30000/generate"
N_SAMPLE = 15
MT = 256


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        for name, path in DATASETS.items():
            prompts = json.load(open(path))[:N_SAMPLE]
            lens, reasons = [], []
            for p in prompts:
                async with s.post(URL, json={"text": p, "sampling_params": {
                        "temperature": 0, "max_new_tokens": MT}}) as r:
                    obj = await r.json()
                meta = obj["meta_info"]
                lens.append(meta["completion_tokens"])
                reasons.append(meta["finish_reason"]["type"])
            early = [l for l in lens if l < MT]
            stop_type = [r for r in reasons if r != "length"]
            print(f"{name:10s}: {len(early)}/{N_SAMPLE} stopped early (completion_tokens<{MT}), "
                  f"finish_reason types seen: {set(reasons)}, "
                  f"lens={lens}")

asyncio.run(main())
