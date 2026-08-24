#!/usr/bin/env python3
"""Measure per-PROMPT draft-time entropy (h_mean) across all three prompt
pools, to rank prompts by real difficulty and build easy/hard/normal prompt
tiers for the recentered entropy_v6 vs echo_full(7-10) comparison.

Requires FEATURE_LOG=1 at server boot. Unlike scripts/calibrate_h_ref.py
(which fires requests CONCURRENTLY in waves and only needs the aggregate
median), this script fires ONE request at a time so each FEATURE_LOG row
can be matched back to the exact prompt that produced it -- concurrent
batches don't preserve request-to-row order reliably, and per-prompt
identity is the whole point here (batch-median h_ref calibration doesn't
need it, per-prompt difficulty tiering does).

mode=uniform (not entropy_v6/echo_full) -- this measures a prompt's OWN
depth-0 draft entropy, independent of the row-survival gate, since the
tiering must reflect prompt difficulty itself, not an artifact of which
gate happened to be active when it was measured.

Output: results/prompt_difficulty_{dataset}.json, each a list of
{prompt_index, h_mean} sorted by h_mean, for downstream easy/normal/hard
tier selection (see scripts/build_difficulty_tiers.py).
"""
import asyncio, json, os, sys

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
FEATURE_LOG_PATH = "/home/ubuntu/sglang_work/feature_log.jsonl"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 128  # matches original h_ref calibration (scripts/calibrate_h_ref.py) -- need
          # the FULL generation's h_mean average, not just the first draft call,
          # since the gate re-reads batch_h_mean at every draft call throughout a
          # request's lifetime, not only at depth 0 of the first token.

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["gsm8k", "humaneval", "alpaca"]
SAMPLE_SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 64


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
    # Mean of h_mean across ALL FEATURE_LOG rows from this single-request
    # generation (one row per verify round) -- this prompt's own average
    # draft-time entropy across its full completion, matching what the gate
    # actually sees call-by-call throughout the request's lifetime (not just
    # the first token's depth-0 reading).
    hs = [r.get("h_mean") for r in rows if r.get("h_mean") is not None]
    return sum(hs) / len(hs) if hs else None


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
        rng = random.Random(42)

        for ds in DATASETS:
            with open(os.path.join(ROOT, "prompts", f"prompts_{ds}.json")) as f:
                pool = json.load(f)

            indices = rng.sample(range(len(pool)), min(SAMPLE_SIZE, len(pool)))
            results = []
            for n_done, idx in enumerate(indices):
                h = await one_prompt(s, pool[idx], MT)
                if h is not None:
                    results.append({"prompt_index": idx, "h_mean": h})
                if n_done % 16 == 0:
                    print(f"[{ds}] {n_done}/{len(indices)} done", flush=True)

            results.sort(key=lambda r: r["h_mean"])
            out_path = os.path.join(ROOT, "results", f"prompt_difficulty_{ds}.json")
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            hs = [r["h_mean"] for r in results]
            print(f"=== {ds}: n={len(hs)}, h_mean range [{min(hs):.3f}, {max(hs):.3f}], "
                  f"median={sorted(hs)[len(hs)//2]:.3f} ===", flush=True)


asyncio.run(main())
