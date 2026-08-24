#!/usr/bin/env python3
"""Test-set variant of calibrate_prompt_difficulty.py -- calibrates the
HELD-OUT prompt pools (prompts/prompts_{gsm8k,alpaca}_test.json, freshly
drawn and disjoint from the training pool; prompts_humaneval_test.json,
necessarily a reuse since HumanEval only has 164 unique problems total --
see scripts/build_test_pools.py) so entropy_v10 (fit on the training 45-bin
data) can be evaluated on genuinely unseen prompts, not the same bins it
was fit on.

Also captures batch_h_std and batch_pmax_mean (in addition to h_mean) per
prompt -- new cheap features added to eagle_worker_v2.patched.py's
FEATURE_LOG output for a possible future v11 classifier. Note:
batch_h_std is measured under this script's one-request-at-a-time regime,
so it is degenerate (always ~0, a batch of 1 has no spread) -- real signal
for that feature would need a concurrent-batch calibration pass instead.
batch_h_mean and batch_pmax_mean ARE meaningful even at batch size 1.

Requires FEATURE_LOG=1 at server boot. mode=uniform, one request at a time
-- same methodology as the training calibration.

Output: results/prompt_difficulty_{dataset}_test.json, each a list of
{prompt_index, h_mean, batch_h_std, batch_pmax_mean} sorted by h_mean.
"""
import asyncio, json, os, sys

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
FEATURE_LOG_PATH = "/home/ubuntu/sglang_work/feature_log.jsonl"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 128  # matches training calibration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["gsm8k", "humaneval", "alpaca"]
SAMPLE_SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 192


def set_uniform():
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05, "mode": "uniform"}
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


def truncate_log():
    open(FEATURE_LOG_PATH, "w").close()


def read_new_rows(min_line):
    rows = []
    with open(FEATURE_LOG_PATH) as f:
        for i, line in enumerate(f):
            if i < min_line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


async def one_prompt(session, prompt, mt):
    with open(FEATURE_LOG_PATH) as f:
        start_line = sum(1 for _ in f)
    async with session.post(URL, json={"text": prompt,
                                       "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        await r.json()
    rows = read_new_rows(start_line)
    if not rows:
        return None
    hs = [r.get("h_mean") for r in rows if r.get("h_mean") is not None]
    bhs = [r.get("batch_h_std") for r in rows if r.get("batch_h_std") is not None]
    bpms = [r.get("batch_pmax_mean") for r in rows if r.get("batch_pmax_mean") is not None]
    if not hs:
        return None
    return {
        "h_mean": sum(hs) / len(hs),
        "batch_h_std": sum(bhs) / len(bhs) if bhs else None,
        "batch_pmax_mean": sum(bpms) / len(bpms) if bpms else None,
    }


async def main():
    set_uniform()
    await asyncio.sleep(0.5)
    truncate_log()

    conn = aiohttp.TCPConnector(limit=8, force_close=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=120)) as s:
        async with s.post("http://127.0.0.1:30000/flush_cache") as r:
            await r.text()
        await asyncio.sleep(1.0)

        import random
        rng = random.Random(1337)  # different seed from training (42) -- irrelevant given disjoint pools, but avoids any doubt

        for ds in DATASETS:
            with open(os.path.join(ROOT, "prompts", f"prompts_{ds}_test.json")) as f:
                pool = json.load(f)

            indices = rng.sample(range(len(pool)), min(SAMPLE_SIZE, len(pool)))
            results = []
            for n_done, idx in enumerate(indices):
                r = await one_prompt(s, pool[idx], MT)
                if r is not None:
                    results.append({"prompt_index": idx, **r})
                if n_done % 16 == 0:
                    print(f"[{ds}] {n_done}/{len(indices)} done", flush=True)

            results.sort(key=lambda r: r["h_mean"])
            out_path = os.path.join(ROOT, "results", f"prompt_difficulty_{ds}_test.json")
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            hs = [r["h_mean"] for r in results]
            print(f"=== {ds} (TEST): n={len(hs)}, h_mean range [{min(hs):.3f}, {max(hs):.3f}], "
                  f"median={sorted(hs)[len(hs)//2]:.3f} ===", flush=True)


asyncio.run(main())
