#!/usr/bin/env python3
"""Does the K_max saturation knee (real hardware ceiling for budget_depth)
sit at a DIFFERENT point depending on batch difficulty?

scripts/calibrate_kmax_saturation.py found the knee sits at ~budget_depth=8
on a normal, unfiltered prompt mix. This script re-runs that same
echo_full-only saturation sweep SEPARATELY on three difficulty tiers built
from real measured per-prompt draft entropy (results/difficulty_tiers.json,
results/difficulty_tier_prompts.json -- see
scripts/calibrate_prompt_difficulty.py). If the knee's location genuinely
shifts between tiers (e.g. easy batches plateau earlier/later than hard
batches), that's direct evidence that the "right" budget depends on input
difficulty -- independent of any echo_full-vs-entropy_v6 comparison, which
is NOT what this script measures (single mode: echo_full only, exactly
like calibrate_kmax_saturation.py).

n=16, rate=0 (true burst) only, matching the original K_max calibration's
scope.
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
METRICS_URL = "http://127.0.0.1:30000/metrics"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
N = 16
RATE = 0
MT = 256
SAMPLE_INTERVAL_S = 0.5
BUDGET_DEPTHS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1
                                   else ["2", "3", "4", "5", "6", "8", "10", "12", "16", "20"])]
TIERS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["easy", "normal", "hard"]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "difficulty_tier_prompts.json")) as f:
    TIER_PROMPTS = json.load(f)

import re
_TOKEN_USAGE_RE = re.compile(r'sglang:token_usage\{[^}]*\}\s+([\d.]+)')


def set_arm(budget_depth):
    base = {"mode": "echo_full", "budget_depth": budget_depth, "tau": TAU,
            "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "e2e": meta.get("e2e_latency"),
            "ntok": meta.get("completion_tokens", 0), "verify": meta.get("spec_verify_ct", 0)}


def read_nvidia_smi():
    import subprocess
    out = subprocess.run(
        ["nvidia-smi",
         "--query-gpu=utilization.gpu,utilization.memory,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5,
    ).stdout.strip()
    sm, mem_ctrl, mem_used = (float(x) for x in out.split(","))
    return sm, mem_ctrl, mem_used


async def read_token_usage(s):
    try:
        async with s.get(METRICS_URL) as r:
            text = await r.text()
        m = _TOKEN_USAGE_RE.search(text)
        return float(m.group(1)) if m else None
    except Exception:
        return None


async def sample_loop(s, samples, stop_event):
    while not stop_event.is_set():
        sm, mem_ctrl, mem_used = await asyncio.to_thread(read_nvidia_smi)
        token_usage = await read_token_usage(s)
        samples.append({"sm_pct": sm, "mem_ctrl_pct": mem_ctrl,
                         "mem_used_mib": mem_used, "token_usage": token_usage})
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=SAMPLE_INTERVAL_S)
        except asyncio.TimeoutError:
            pass


def summarize_samples(samples):
    if not samples:
        return {}
    sm = [x["sm_pct"] for x in samples]
    mc = [x["mem_ctrl_pct"] for x in samples]
    tu = [x["token_usage"] for x in samples if x["token_usage"] is not None]
    out = {"sm_pct_mean": statistics.mean(sm), "mem_ctrl_pct_mean": statistics.mean(mc)}
    out["token_usage_mean"] = statistics.mean(tu) if tu else None
    return out


async def run_cell(s, prompts, mt, seed):
    import random
    rng = random.Random(seed)
    picks = [prompts[rng.randrange(len(prompts))] for _ in range(N)]

    samples = []
    stop_event = asyncio.Event()
    sampler = asyncio.create_task(sample_loop(s, samples, stop_event))

    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt) for p in picks], return_exceptions=True)
    wall = time.monotonic() - t0

    stop_event.set()
    await sampler

    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    regime = summarize_samples(samples)
    return {
        "fail": fail, "throughput": tot / wall,
        "mat": tot / ver if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        **regime,
    }


async def measure(s, budget_depth, prompts, seed):
    set_arm(budget_depth)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, prompts, min(24, MT), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, prompts, MT, seed)


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm(4); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, TIER_PROMPTS["normal"], 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput", "e2e_p50", "sm_pct_mean", "mem_ctrl_pct_mean", "token_usage_mean"]
        all_med = {}

        for tier in TIERS:
            prompts = TIER_PROMPTS[tier]
            all_med[tier] = {}
            for bd in BUDGET_DEPTHS:
                pass_results = []
                for p_idx in range(NPASS):
                    seed = hash((tier, bd)) % 100000 + p_idx * 251
                    r = await measure(s, bd, prompts, seed=seed)
                    pass_results.append(r)
                    if r:
                        print(f"[{tier:6s} bd={bd:2d} pass{p_idx}] MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                              f"e2e_p50={r['e2e_p50']*1000:7.1f}ms sm%={r['sm_pct_mean']:5.1f} "
                              f"fail={r['fail']}", flush=True)
                    else:
                        print(f"[{tier:6s} bd={bd:2d} pass{p_idx}] FAILED", flush=True)

                rs = [r for r in pass_results if r]
                if len(rs) >= 2:
                    med = {k: statistics.median([r[k] for r in rs if r.get(k) is not None]) for k in METRICS}
                    all_med[tier][bd] = med
                    print(f"  === {tier} bd={bd} MEDIAN: MAT={med['mat']:.4f} tput={med['throughput']:.2f} "
                          f"e2e_p50={med['e2e_p50']*1000:.1f}ms sm%={med['sm_pct_mean']:.1f} ===\n", flush=True)

        print("\n=== FULL SUMMARY: K_max saturation knee by difficulty tier (n=16, rate=0) ===", flush=True)
        for tier in TIERS:
            print(f"\n-- {tier} --", flush=True)
            header = f"{'bd':>3} {'MAT':>7} {'tput':>8} {'e2e_p50':>9} {'sm%':>6}"
            print(header, flush=True)
            for bd in BUDGET_DEPTHS:
                m = all_med.get(tier, {}).get(bd)
                if m:
                    print(f"{bd:3d} {m['mat']:7.3f} {m['throughput']:8.2f} {m['e2e_p50']*1000:9.1f} {m['sm_pct_mean']:6.1f}", flush=True)
                else:
                    print(f"{bd:3d}  -- FAILED --", flush=True)


asyncio.run(main())
