#!/usr/bin/env python3
"""Calibrate K_max (budget_depth) against THIS hardware's real saturation
point, instead of using budget_depth=4 as an unexamined default.

Motivation: budget_depth=4 has been used as the constant baseline for every
echo_full/entropy_v6 comparison this session, but it was never actually
derived from this machine's compute characteristics -- it's just this
repo's inherited default (see mvss_ext/sglang_budget_gate.py:255). K_max =
batch_size * budget_depth is the shared row-step pool every draft call
spends (mvss_ext/eagle_worker_v2.patched.py:822-827); raising budget_depth
lets more rows survive to greater depths before the gate's "collapse to
top-1" fallback kicks in (sglang_budget_gate.py:591-602 when max_rows<=0).
More surviving depth should raise MAT, but ONLY up to the point where the
GPU itself saturates (SM%, memory bandwidth) -- past that, extra draft
compute is scheduled onto an already-full GPU and throughput should
plateau or invert even as MAT keeps climbing (more accepted tokens per
verify round, but fewer verify rounds fit per second).

Single-arm (echo_full only, mode held fixed) -- this is NOT a policy
comparison, it's an absolute hardware-saturation sweep. Sweeps
budget_depth across a wide range (below and at/above speculative_num_steps
=8, since past 8 the budget literally cannot bind -- every row could
survive every depth if confidence allowed it, so 8 is a natural upper
bound for this specific server config) at a fixed, representative n
(matches the sweep methodology's medium load point elsewhere this
session). Samples GPU SM%/mem-controller%/KV token-usage concurrently via
nvidia-smi + the metrics endpoint, exact pattern from scripts/regime_diag.
py's sample_loop/summarize_samples (reused directly, not reimplemented).

Look for: the budget_depth value where sm_pct_mean is already pinned near
its ceiling (this session's regime_diag.json found saturation by n=64,
94-98% through n=256) AND throughput stops increasing with budget_depth
(or starts decreasing) even as MAT keeps rising -- that's the real
hardware-saturation point, distinct from where the row-budget pool itself
stops binding (which GATE_DEBUG_STATS's cap_bound_frac would show
separately, not measured here).
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
METRICS_URL = "http://127.0.0.1:30000/metrics"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
N = 32
RATE = 8
MT = 256
SAMPLE_INTERVAL_S = 0.5
BUDGET_DEPTHS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1
                                   else ["2", "3", "4", "5", "6", "8", "12", "16"])]

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_gsm8k.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)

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


async def one(s, prompt, mt, delay):
    if delay > 0:
        await asyncio.sleep(delay)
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
    out = {
        "sm_pct_mean": statistics.mean(sm),
        "mem_ctrl_pct_mean": statistics.mean(mc),
    }
    out["token_usage_mean"] = statistics.mean(tu) if tu else None
    return out


async def run_cell(s, n, rate, mt, seed):
    rng = __import__("random").Random(seed)
    delays, t = [], 0.0
    for _ in range(n):
        delays.append(t)
        if rate:
            t += rng.expovariate(rate)
    prompts = [POOL[i % len(POOL)] for i in range(n)]

    samples = []
    stop_event = asyncio.Event()
    sampler = asyncio.create_task(sample_loop(s, samples, stop_event))

    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt, d) for p, d in zip(prompts, delays)],
                               return_exceptions=True)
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


async def measure(s, budget_depth, n, rate, mt, seed):
    set_arm(budget_depth)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, max(4, n // 4), rate, min(24, mt), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, n, rate, mt, seed)


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm(4); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput", "e2e_p50", "sm_pct_mean", "mem_ctrl_pct_mean", "token_usage_mean"]
        all_med = {}

        for bd in BUDGET_DEPTHS:
            pass_results = []
            for p_idx in range(NPASS):
                seed = bd * 1013 + p_idx * 251 + 7
                r = await measure(s, bd, N, RATE, MT, seed=seed)
                pass_results.append(r)
                if r:
                    print(f"[bd={bd:2d} pass{p_idx}] MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                          f"e2e_p50={r['e2e_p50']*1000:7.1f}ms sm%={r['sm_pct_mean']:5.1f} "
                          f"mem_ctrl%={r['mem_ctrl_pct_mean']:5.1f} kv_usage={r['token_usage_mean']} "
                          f"fail={r['fail']}", flush=True)
                else:
                    print(f"[bd={bd:2d} pass{p_idx}] FAILED", flush=True)

            rs = [r for r in pass_results if r]
            if len(rs) >= 2:
                med = {k: statistics.median([r[k] for r in rs if r.get(k) is not None]) for k in METRICS}
                all_med[bd] = med
                print(f"\n=== budget_depth={bd} MEDIAN over {len(rs)} passes ===")
                print(f"  MAT={med['mat']:.4f}  throughput={med['throughput']:.2f}  "
                      f"e2e_p50={med['e2e_p50']*1000:.1f}ms  sm%={med['sm_pct_mean']:.1f}  "
                      f"mem_ctrl%={med['mem_ctrl_pct_mean']:.1f}  kv_usage={med['token_usage_mean']}\n", flush=True)

        print("\n=== FULL SUMMARY: budget_depth saturation sweep (n=64, rate=8, echo_full only) ===", flush=True)
        header = f"{'bd':>3} {'MAT':>7} {'tput':>8} {'e2e_p50':>9} {'sm%':>6} {'mem_ctrl%':>10} {'kv_usage':>9}"
        print(header, flush=True)
        for bd in BUDGET_DEPTHS:
            m = all_med.get(bd)
            if not m:
                print(f"{bd:3d}  -- FAILED --", flush=True)
                continue
            print(f"{bd:3d} {m['mat']:7.3f} {m['throughput']:8.2f} {m['e2e_p50']*1000:9.1f} "
                  f"{m['sm_pct_mean']:6.1f} {m['mem_ctrl_pct_mean']:10.1f} {m['token_usage_mean']:9.3f}", flush=True)


asyncio.run(main())
