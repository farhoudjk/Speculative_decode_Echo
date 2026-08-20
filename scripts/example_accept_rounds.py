#!/usr/bin/env python3
"""Concrete worked examples: for a few humaneval prompts, run ONE generation
under each arm and show, round by round, how many draft tokens the target
model actually accepted (spec_correct_drafts_histogram -- a REAL measured
per-round distribution, unlike spec_num_proposed_drafts). Also prints the
generated text so the accept pattern can be read against real content.

Note on scope: the API does not expose the literal draft-vs-target TOKEN
IDENTITY at each verify step (which specific candidate token was proposed
and rejected) -- only the per-round ACCEPTED-COUNT histogram and the final
text. That's the deepest level available without instrumenting the verify
kernel itself.
"""
import json, asyncio, aiohttp
from transformers import AutoTokenizer

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
import os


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


async def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    prompts = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts", "prompts_humaneval.json")))[:3]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as s:
        for label in ["priced_scaled_full", "echo_full"]:
            set_arm(label)
            await asyncio.sleep(0.3)
            print(f"\n{'='*70}\nARM: {label}\n{'='*70}")
            for i, p in enumerate(prompts):
                async with s.post(URL, json={"text": p, "sampling_params": {
                        "temperature": 0, "max_new_tokens": 64}}) as r:
                    obj = await r.json()
                meta = obj["meta_info"]
                hist = meta.get("spec_correct_drafts_histogram") or meta.get("spec_accept_histogram")
                verify_ct = meta.get("spec_verify_ct")
                accept_len = meta.get("spec_accept_length")
                text = obj["text"]
                print(f"\n--- prompt[{i}] (first 80 chars): {p[:80]!r}")
                print(f"completion_tokens={meta.get('completion_tokens')} verify_rounds={verify_ct} "
                      f"mean_accept_length={accept_len:.3f}")
                print(f"per-round accept-count histogram (index=#accepted that round, value=#rounds): {hist}")
                if hist:
                    total_rounds = sum(hist)
                    for idx, cnt in enumerate(hist):
                        if cnt:
                            print(f"    {cnt:3d}/{total_rounds} rounds accepted exactly {idx} draft token(s)")
                print(f"generated text: {text[:200]!r}")

asyncio.run(main())
