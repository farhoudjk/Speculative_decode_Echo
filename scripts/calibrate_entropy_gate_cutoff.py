#!/usr/bin/env python3
"""Derive entropy_gate's h_cutoff empirically: the h at which measured
SPEC step time exceeds measured BYPASS (normal decode) step time.

Per entropy_gate's spec: do NOT guess h_cutoff, and do NOT reuse h_ref
(a centring constant) -- h_cutoff is a break-even point, a different
question entirely.

Method: fire real traffic at n=16 (matching the spec's stated BS=16
observation) against two separately-booted server configs:
  - SPEC arm:    speculative_num_steps=8   (this repo's normal config)
  - BYPASS arm:  speculative_num_steps=0, speculative_num_draft_tokens=1
                 (the existing SGLang static bypass mechanism, fixed this
                 session -- see eagle_worker_v2.patched.py's verify()
                 bugfix and launch_server_llama31_spec0.sh's paired
                 draft-tokens=1 config)

Both arms log per-DECODE-STEP (h_mean, elapsed_s) via STEP_TIME_LOG=1
(mvss_ext/eagle_worker_v2.patched.py's _step_time_log_write, wraps
draft-or-trivial-verify -> verify -> draft_extend, i.e. exactly the region
entropy_gate's bypass decision would trade off). This script does NOT boot
servers itself (two different launch scripts / speculative_num_steps
values can't coexist in one process) -- it assumes the target server is
ALREADY running with STEP_TIME_LOG=1, fires load, then the caller must
restart the server with the other config and re-run this script pointed at
a different output path.

Usage: python3 calibrate_entropy_gate_cutoff.py <arm_label> <output_suffix> [batch_size] [pool]
  arm_label: informational only, stamped into each row
  output_suffix: results/entropy_gate_calib_<output_suffix>.json
  batch_size: N for this calibration pass (default 16) -- added to check
  whether the fraction of steps above h_cutoff, and the resulting go/no-go
  ceiling, is stable across batch sizes (n=8, n=16, n=20 all checked) or
  shifts with batch composition.
  pool: "full" (default, all 45-bin prompts) or "hardest" (top-6-bin-only
  pool from scripts/build_hardest_pool.py) -- random draws from the full
  pool almost never produce a batch whose MEAN h clears entropy_gate's high
  cutoff (needs most/all rows independently hard), so "hardest" restricts
  the draw pool to already-hard individual prompts to get enough natural
  high-h-batch coverage for a less noisy throughput-at-high-h estimate.
"""
import asyncio, json, os, sys, time

import aiohttp

URL = "http://127.0.0.1:30000/generate"
STEP_TIME_LOG_PATH = "/home/ubuntu/sglang_work/step_time_log.jsonl"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 16
MT = 256
NPASS = 8  # enough passes to get a wide h spread and many decode steps per pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARM_LABEL = sys.argv[1] if len(sys.argv) > 1 else "unknown"
OUT_SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ARM_LABEL
POOL_CHOICE = sys.argv[4] if len(sys.argv) > 4 else "full"

if POOL_CHOICE == "hardest":
    with open(os.path.join(ROOT, "prompts", "prompts_hardest_tier.json")) as f:
        POOL = json.load(f)
else:
    with open(os.path.join(ROOT, "results", "entropy_bins_45.json")) as f:
        BINS = json.load(f)
    POOL = [p for b in BINS for p in b["prompts"]]


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        return await r.json()


def truncate_log():
    open(STEP_TIME_LOG_PATH, "w").close()


def read_new_rows(min_line):
    rows = []
    with open(STEP_TIME_LOG_PATH) as f:
        for i, line in enumerate(f):
            if i < min_line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


async def run_pass(s, seed):
    import random
    rng = random.Random(seed)
    picks = [POOL[rng.randrange(len(POOL))] for _ in range(N)]

    with open(STEP_TIME_LOG_PATH) as f:
        start_line = sum(1 for _ in f)

    results = await asyncio.gather(*[one(s, p, MT) for p in picks], return_exceptions=True)
    fail = sum(1 for r in results if isinstance(r, Exception))

    rows = read_new_rows(start_line)
    return rows, fail


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        truncate_log()
        await flush(s)

        # discarded warmup
        await run_pass(s, seed=999)
        truncate_log()
        await flush(s)

        all_rows = []
        total_fail = 0
        for p_idx in range(NPASS):
            rows, fail = await run_pass(s, seed=12345 + p_idx * 977)
            all_rows.extend(rows)
            total_fail += fail
            hs = [r["h_mean"] for r in rows if r.get("h_mean") is not None]
            ts = [r["elapsed_s"] for r in rows if r.get("elapsed_s") is not None]
            print(f"[pass {p_idx}] {len(rows)} step-rows, fail={fail}, "
                  f"h_mean range=[{min(hs):.3f},{max(hs):.3f}]" if hs else f"[pass {p_idx}] no h data",
                  flush=True)

        out_path = os.path.join(ROOT, "results", f"entropy_gate_calib_{OUT_SUFFIX}.json")
        with open(out_path, "w") as f:
            json.dump({"arm": ARM_LABEL, "rows": all_rows, "fail": total_fail}, f)
        print(f"\nsaved {len(all_rows)} step-rows (fail={total_fail}) to {out_path}", flush=True)


asyncio.run(main())
