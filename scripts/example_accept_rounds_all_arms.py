#!/usr/bin/env python3
"""All-arms variant of example_accept_rounds.py: for a few humaneval prompts,
run ONE generation under EVERY gate mode at max_new_tokens=1024 and show,
round by round, how many draft tokens the target model actually accepted
(spec_correct_drafts_histogram -- a REAL measured per-round distribution,
unlike spec_num_proposed_drafts). Also prints the generated text so the
accept pattern can be read against real content.

Arm order: priced_scaled_full (primary arm) and echo_full (baseline) run
first, then the remaining arms for full-sweep context.

Note on scope: the API does not expose the literal draft-vs-target TOKEN
IDENTITY at each verify step (which specific candidate token was proposed
and rejected) -- only the per-round ACCEPTED-COUNT histogram and the final
text. That's the deepest level available without instrumenting the verify
kernel itself.
"""
import json, asyncio, aiohttp, os
from transformers import AutoTokenizer

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
MAX_NEW_TOKENS = 1024
MODEL_PATH = os.environ.get("SDE_MODEL_PATH", "meta-llama/Llama-3.1-8B-Instruct")

# priced_scaled_full = this repo's arm under test; echo_full = paper-faithful
# baseline. Both first, then the rest of the arm family for full context.
ARMS = [
    "priced_scaled_full",
    "echo_full",
    "uniform",
    "echo",
    "mvss",
    "priced",
    "priced_scaled",
    "echo_dense",
]


def set_arm(mode):
    cfg = {
        "mode": mode,
        "budget_depth": 4,
        "tau": TAU,
        "mvss_quantile": 0.5,
        "tau_floor": 0.02,
        "floor_scale": 0.05,
    }
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    # Without this, SGLang's radix/prefix cache serves the cached KV state
    # (and thus the exact same verify_ct/accept_length/text) for repeat hits
    # on the same prompt at temperature=0, regardless of gate mode -- the
    # draft-gate is never re-exercised on a cache hit since there's nothing
    # left to speculatively decode. See scripts/full_sweep_datasets.py for
    # the same pattern in this repo's own sweep methodology.
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def main():
    AutoTokenizer.from_pretrained(MODEL_PATH)
    prompts_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "prompts", "prompts_humaneval.json",
    )
    prompts = json.load(open(prompts_path))[:3]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        for label in ARMS:
            set_arm(label)
            await asyncio.sleep(0.3)
            print(f"\n{'='*70}\nARM: {label}\n{'='*70}")
            for i, p in enumerate(prompts):
                await flush(s)
                async with s.post(URL, json={"text": p, "sampling_params": {
                        "temperature": 0, "max_new_tokens": MAX_NEW_TOKENS}}) as r:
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
