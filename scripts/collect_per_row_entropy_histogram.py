"""Build a REAL per-row depth-0 entropy histogram from live decode traffic.

Why this exists: entropy_gate_h_cutoff (1.35) was calibrated against
results/entropy_bins_45.json, whose 45 rows are batch MEANS of depth-0
entropy. entropy_gate_v2 and entropy_gate_v3 threshold PER-ROW entropy
against that same number. v3 measured MAT collapsing to ~1.15 at h=1.35,
i.e. nearly every row demoted -- consistent with the per-row distribution
having a much fatter right tail than the batch-mean one, but never
measured. This script measures it.

Method: enable the STEP_TIME_LOG sentinel (the file-based toggle -- env
vars do not reliably reach the sglang scheduler subprocess), run several
concurrent mixed batches through a mode that populates the per-row
entropy vector, then flatten the new `row_h_values` JSONL field across
every logged decode step.

Prompt pool is deliberately the UNION of all 45 bins' prompts (real
prompts, bin labels ignored -- we want the natural spread of individual
rows, not a mean-stratified sample) plus the open-ended prose set, so
both tails of the per-row distribution are represented.
"""
import asyncio
import json
import os
import random
import statistics
import sys
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
SENTINEL = "/home/ubuntu/sglang_work/step_time_log.enable"
LOGPATH = "/home/ubuntu/sglang_work/step_time_log.jsonl"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from smoke_entropy_gate_v2 import OPEN_ENDED  # noqa: E402


def build_pool():
    bins = json.load(open(os.path.join(ROOT, "results", "entropy_bins_45.json")))
    pool = []
    for b in bins:
        pool.extend(b.get("prompts", []))
    # de-dup, preserve order
    seen, uniq = set(), []
    for p in pool:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq, list(OPEN_ENDED)


def set_mode(mode="entropy_gate"):
    base = {
        "tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05,
        "mode": mode, "budget_depth": 8,
        "entropy_gate_h_cutoff": 1.35,
        "entropy_gate_bypass_enabled": True,
    }
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def one(s, prompt):
    async with s.post(URL, json={
        "text": prompt,
        "sampling_params": {"temperature": 0, "max_new_tokens": MT},
    }) as r:
        if r.status != 200:
            return {"error": f"HTTP {r.status}"}
        return await r.json()


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def stats_of(vals):
    if not vals:
        return {}
    sv = sorted(vals)
    return {
        "n": len(sv),
        "mean": statistics.fmean(sv),
        "median": statistics.median(sv),
        "std": statistics.pstdev(sv) if len(sv) > 1 else 0.0,
        "min": sv[0],
        "max": sv[-1],
        "p10": pct(sv, 0.10), "p25": pct(sv, 0.25), "p50": pct(sv, 0.50),
        "p70": pct(sv, 0.70), "p75": pct(sv, 0.75), "p80": pct(sv, 0.80),
        "p85": pct(sv, 0.85), "p90": pct(sv, 0.90), "p95": pct(sv, 0.95),
        "p99": pct(sv, 0.99),
    }


def frac_below(vals, cutoff):
    if not vals:
        return None
    return sum(1 for v in vals if v <= cutoff) / len(vals)


async def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    passes = int(sys.argv[2]) if len(sys.argv) > 2 else 6

    code_pool, open_pool = build_pool()
    print(f"prompt pool: {len(code_pool)} bin prompts + {len(open_pool)} open-ended",
          flush=True)

    set_mode("entropy_gate")
    await asyncio.sleep(1.5)

    # Do NOT rename/delete the log to "start fresh": the worker holds an
    # OPEN file handle to this path, so a rename leaves it writing into the
    # renamed inode and the new path never appears (this exact gotcha ate
    # the first collection run). Instead record the current byte offset and
    # parse only what is appended after it.
    start_offset = os.path.getsize(LOGPATH) if os.path.exists(LOGPATH) else 0
    open(SENTINEL, "w").close()
    await asyncio.sleep(0.5)

    rng = random.Random(1234)
    errors = 0
    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(
        connector=conn, timeout=aiohttp.ClientTimeout(total=900)
    ) as s:
        for p_i in range(passes):
            # mix: alternate a random bin prompt with a random open-ended one
            batch = []
            for i in range(n):
                if i % 2 == 0:
                    batch.append(rng.choice(code_pool))
                else:
                    batch.append(rng.choice(open_pool))
            await flush(s)
            t0 = time.monotonic()
            res = await asyncio.gather(*[one(s, p) for p in batch])
            wall = time.monotonic() - t0
            bad = sum(1 for o in res if "error" in o)
            errors += bad
            toks = sum(o.get("meta_info", {}).get("completion_tokens", 0)
                       for o in res if "error" not in o)
            print(f"pass {p_i+1}/{passes}: {toks} tok in {wall:.1f}s "
                  f"({toks/wall:.1f} tok/s) errors={bad}", flush=True)

    await asyncio.sleep(1.0)
    os.remove(SENTINEL)
    await asyncio.sleep(0.5)

    # ---- parse ----
    row_vals, mean_vals, steps_with_rows, total_steps = [], [], 0, 0
    with open(LOGPATH) as f:
        f.seek(start_offset)
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            total_steps += 1
            rv = r.get("row_h_values")
            if rv:
                row_vals.extend(float(x) for x in rv)
                steps_with_rows += 1
            if r.get("h_mean") is not None:
                mean_vals.append(float(r["h_mean"]))

    per_row = stats_of(row_vals)
    per_step_mean = stats_of(mean_vals)

    bins45 = json.load(open(os.path.join(ROOT, "results", "entropy_bins_45.json")))
    bin_means = [b["h_mean_mean"] for b in bins45 if b.get("h_mean_mean") is not None]
    batch_mean_dist = stats_of(bin_means)

    def pct_of(vals, cutoff):
        f = frac_below(vals, cutoff)
        return None if f is None else 100.0 * f

    out = {
        "config": {"n": n, "passes": passes, "mode": "entropy_gate",
                   "max_new_tokens": MT, "errors": errors,
                   "total_logged_steps": total_steps,
                   "steps_with_row_h": steps_with_rows},
        "per_row_entropy": per_row,
        "per_step_batch_mean_entropy": per_step_mean,
        "entropy_bins_45_h_mean_mean": batch_mean_dist,
        "cutoff_1.35_position": {
            "percentile_in_per_row": pct_of(row_vals, 1.35),
            "percentile_in_per_step_batch_mean": pct_of(mean_vals, 1.35),
            "percentile_in_entropy_bins_45": pct_of(bin_means, 1.35),
            "per_row_frac_at_or_below_1.35_kept": frac_below(row_vals, 1.35),
            "per_row_frac_above_1.35_demoted": (
                None if not row_vals else 1.0 - frac_below(row_vals, 1.35)),
        },
        "demotion_rate_by_cutoff": {
            str(c): (None if not row_vals else 1.0 - frac_below(row_vals, c))
            for c in (1.35, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.5)
        },
        "raw_per_row_values": row_vals,
        "raw_per_step_h_mean": mean_vals,
    }
    p = os.path.join(ROOT, "results", "per_row_entropy_histogram.json")
    with open(p, "w") as f:
        json.dump(out, f)
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("raw_per_row_values", "raw_per_step_h_mean")},
                     indent=2))
    print(f"wrote {p}")


if __name__ == "__main__":
    asyncio.run(main())
