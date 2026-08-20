#!/usr/bin/env python3
"""entropy_v6 vs echo_full on DeepSeek-R1-Distill-Llama-8B (target) +
yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B (draft) -- ALL FOUR metrics in
one sweep: throughput, MAT, ITL (inter-token latency), e2e latency.

Uses entropy_v6_h_ref=1.7368, DeepSeek's own REAL measured median h_mean
(results/feature_log_deepseek_calibration.json, n=13316 uniform-mode rows
via scripts/calibrate_h_ref.py) -- NOT Qwen3's h_ref=1.372, which the
uncalibrated first attempt on this model used and got flat-to-negative
results (mat -0.31% to +0.27% at n=32, vs Qwen3's consistent +2% to +6%).
DeepSeek's draft distributions run systematically more uncertain on average
than Qwen3's, so the Qwen3 reference point made nearly every DeepSeek batch
look "above reference," biasing the gate toward the shallow/width-favoring
branch far more than intended. This script is the recalibrated retest.

Earlier sweeps this session (diag_entropy_v3/v4/v5_v6.py) only measured
throughput/MAT via a plain (non-streaming) /generate call. ITL/e2e were only
ever measured separately, for entropy_v3, in diag_latency_echo_vs_entropy.py
-- an inconsistency: later modes (v4, v5, v6) were never checked on latency
at all. This script folds both instrumentation paths into one sweep so every
metric comes from the SAME requests, not a separate re-run that could land
on different noise.

Method: stream every request (SSE) and record client-observed arrival
timestamps for ITL, exactly like diag_latency_echo_vs_entropy.py. Throughput
and MAT are computed from the same streamed responses' meta_info
(completion_tokens, spec_verify_ct) -- no second non-streaming pass needed.

entropy_v6 only (not v5 -- already decisively rejected on throughput/MAT,
-9% to -11% at every cell tested, no need to spend GPU time confirming it's
also bad on latency).

Uses PAIRED per-pass diffs (mean of per-pass %, not diff-of-independently-
taken-medians) -- diag_entropy_v5_v6.py's median-based diff was shown to
mismatch passes when arm and baseline medians land on different passes
(n=128/rate=4 read +0.06% via diff-of-medians vs the real +1.25% via paired
per-pass mean). Every diff below is the paired version.

Same n x rate grid as every other diag_entropy_*.py for direct
comparability. Alpaca prompts (chat/instruction, real entropy variation --
see results/tree_report.html's dataset note for why HumanEval was dropped).
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["entropy_v6", "echo_full"]
NS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["64", "128"])]
RATES = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["4", "8", "16"])]
MT = 256

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_alpaca.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_v6":
        base["mode"] = "entropy_v6"
        base["entropy_v6_h_ref"] = 1.7368
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
    elif label == "echo_full":
        base["mode"] = "echo_full"
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one_stream(s, prompt, mt, delay):
    if delay > 0:
        await asyncio.sleep(delay)
    t_start = time.monotonic()
    arrivals = []
    meta_final = None
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt},
                                 "stream": True}) as r:
        async for line in r.content:
            line = line.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            now = time.monotonic()
            arrivals.append(now)
            obj = json.loads(payload)
            meta_final = obj.get("meta_info", meta_final)
    if not arrivals or meta_final is None:
        return None
    itls = [arrivals[i] - arrivals[i - 1] for i in range(1, len(arrivals))]
    ttft = arrivals[0] - t_start
    return {
        "ttft": ttft,
        "itls": itls,
        "e2e_latency": meta_final.get("e2e_latency"),
        "ntok": meta_final.get("completion_tokens", 0),
        "verify_ct": meta_final.get("spec_verify_ct", 0),
    }


async def run_cell(s, n, rate, mt, seed):
    import random
    rng = random.Random(seed)
    delays, t = [], 0.0
    for _ in range(n):
        delays.append(t)
        if rate:
            t += rng.expovariate(rate)
    prompts = [POOL[i % len(POOL)] for i in range(n)]
    t0 = time.monotonic()
    res = await asyncio.gather(*[one_stream(s, p, mt, d) for p, d in zip(prompts, delays)],
                               return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if r is not None and not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify_ct"] for r in ok)
    all_itls = [x for r in ok for x in r["itls"]]
    e2e_vals = [r["e2e_latency"] for r in ok if r["e2e_latency"] is not None]

    def p95(vals):
        if not vals:
            return None
        if len(vals) >= 20:
            return statistics.quantiles(vals, n=20)[18]
        return max(vals)  # too few samples for a real p95 -- max is the honest fallback

    return {
        "fail": fail,
        "throughput": tot / wall,
        "mat": tot / ver if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "e2e_p95": p95(e2e_vals),
        "itl_mean": statistics.mean(all_itls) if all_itls else None,
        "itl_p95": p95(all_itls),
    }


async def measure(s, label, n, rate, mt, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, max(4, n // 4), rate, min(24, mt), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, n, rate, mt, seed)


def orders_for(items, p_idx):
    rot = p_idx % len(items)
    return items[rot:] + items[:rot]


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput", "e2e_p50", "e2e_p95", "itl_mean", "itl_p95"]

        for n in NS:
            for rate in RATES:
                pass_results = {}
                for p_idx in range(NPASS):
                    order = orders_for(ITEMS, p_idx)
                    for label in order:
                        seed = n * 13 + p_idx * 251 + rate * 977 + 7
                        r = await measure(s, label, n, rate, MT, seed=seed)
                        pass_results[(label, p_idx)] = r
                        if r:
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:12s} "
                                  f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                                  f"e2e_p50={r['e2e_p50']*1000:7.1f}ms e2e_p95={r['e2e_p95']*1000:7.1f}ms "
                                  f"itl_mean={r['itl_mean']*1000:6.2f}ms itl_p95={r['itl_p95']*1000:6.2f}ms fail={r['fail']}")
                        else:
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:12s} FAILED")

                # Paired per-pass diffs -- mean of per-pass %, not diff of
                # independently-taken medians (see module docstring).
                diffs = {k: [] for k in METRICS}
                for p in range(NPASS):
                    e = pass_results.get(("echo_full", p))
                    a = pass_results.get(("entropy_v6", p))
                    if e and a:
                        for k in METRICS:
                            if e[k] and a[k]:
                                diffs[k].append(100 * (a[k] - e[k]) / e[k])

                print(f"\n=== n={n} rate={rate}: entropy_v6 vs echo_full, PAIRED per-pass mean over {NPASS} passes ===")
                for k in METRICS:
                    if diffs[k]:
                        sign = "+" if statistics.mean(diffs[k]) >= 0 else ""
                        print(f"  {k:12s} {sign}{statistics.mean(diffs[k]):.2f}%  (n={len(diffs[k])} passes)")
                print()


asyncio.run(main())
