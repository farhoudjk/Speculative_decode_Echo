#!/usr/bin/env python3
"""Diagnostic: (1) input-token length stats per dataset using the real
Qwen3-8B tokenizer, (2) whether generation actually hits the full
max_new_tokens=32 or gets cut short by EOS for any dataset (a real
confound for throughput comparisons if it varies by dataset), (3) rough
lexical/structural stats (word count, newline density as a code-vs-prose
signal).
"""
import json, statistics, asyncio, aiohttp
from transformers import AutoTokenizer

DATASETS = {
    "gsm8k": "/home/farhoud/sglang_work/prompts_gsm8k.json",
    "alpaca": "/home/farhoud/sglang_work/prompts_alpaca.json",
    "humaneval": "/home/farhoud/sglang_work/prompts_humaneval.json",
}

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

print("=== input prompt stats (n=256 each) ===")
for name, path in DATASETS.items():
    prompts = json.load(open(path))
    ntoks = [len(tok.encode(p)) for p in prompts]
    nwords = [len(p.split()) for p in prompts]
    nlines = [p.count("\n") for p in prompts]
    nchars = [len(p) for p in prompts]
    print(f"{name:10s} tokens: mean={statistics.mean(ntoks):6.1f} median={statistics.median(ntoks):6.1f} "
          f"min={min(ntoks):4d} max={max(ntoks):4d} stdev={statistics.stdev(ntoks):6.1f}")
    print(f"{'':10s} words:  mean={statistics.mean(nwords):6.1f}  chars: mean={statistics.mean(nchars):6.1f}  "
          f"newlines: mean={statistics.mean(nlines):5.1f} (code/structure signal)")

print("\n=== sample prompts (first 200 chars) ===")
for name, path in DATASETS.items():
    prompts = json.load(open(path))
    print(f"--- {name} [0] ---")
    print(repr(prompts[0][:200]))
    print(f"--- {name} [50] ---")
    print(repr(prompts[50][:200]))


async def check_completion_lengths():
    print("\n=== actual output length @ max_new_tokens=32, temperature=0 (n=30 sample each) ===")
    URL = "http://127.0.0.1:30000/generate"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as s:
        for name, path in DATASETS.items():
            prompts = json.load(open(path))[:30]
            lens = []
            for p in prompts:
                async with s.post(URL, json={"text": p, "sampling_params": {
                    "temperature": 0, "max_new_tokens": 32}}) as r:
                    obj = await r.json()
                    lens.append(obj["meta_info"]["completion_tokens"])
            hit_max = sum(1 for l in lens if l >= 32)
            print(f"{name:10s} completion_tokens: mean={statistics.mean(lens):5.2f} min={min(lens):3d} "
                  f"max={max(lens):3d}  hit_max(32)={hit_max}/{len(lens)}  "
                  f"stopped_early={len(lens)-hit_max}/{len(lens)}")

asyncio.run(check_completion_lengths())
