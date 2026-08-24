#!/usr/bin/env python3
"""entropy_v6 vs echo_full, ALL FOUR metrics (throughput, MAT, ITL, e2e
latency), on the Alpaca chat/instruction prompt set --
Llama-3.1-8B-Instruct (target) + lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-
SpecForge (draft).

Uses entropy_v6_h_ref=1.5914, Llama-3.1's own REAL measured median h_mean
(results/feature_log_llama31_calibration.json, n=8518 uniform-mode rows via
scripts/calibrate_h_ref.py). Third model calibrated this session -- Qwen3-8B
h_ref=1.372 (lowest, most confident drafts), DeepSeek-R1-Distill-Llama-8B
h_ref=1.7368 (highest, most uncertain drafts), Llama-3.1 sits in between.
Per-model recalibration is required for entropy_v6 to produce a meaningful
signal at all -- confirmed on DeepSeek, where using Qwen3's h_ref gave
flat/negative results until recalibrated. Third Llama-3.1 dataset this
session, after GSM8K (results/entropy_v6_llama31_gsm8k_results.json, MAT
+14.6% to +19.1% in all 16 cells -- by far the strongest result across all
three models tested this session) and HumanEval (similarly clean, MAT
+11.2% to +14.4%). Alpaca's open-ended chat/instruction prompts are the
least structured, most open-ended of the three workloads tested -- checks
whether this unusually large effect holds on Qwen3's own weakest dataset
(Alpaca was the smallest-margin win of the three there) or is specific to
more structured, code/reasoning-shaped prompts.

Same measurement method as diag_entropy_v6_full_metrics.py (stream every
request via SSE, record client-observed arrival timestamps for ITL,
throughput/MAT from the same streamed responses' meta_info -- no second
non-streaming pass). Uses PAIRED per-pass diffs throughout (mean of
per-pass %, not diff-of-independently-taken-medians).

Supports rate=0 (true burst: all n requests arrive simultaneously, no
Poisson stagger -- see run_cell's `if rate:` guard) alongside the normal
Poisson rates.
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["entropy_v6", "echo_full"]
NS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["32", "64", "128", "256"])]
RATES = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0", "4", "8", "16"])]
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
        base["entropy_v6_h_ref"] = 1.5914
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
        return max(vals)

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
        all_med = {}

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
                                  f"itl_mean={r['itl_mean']*1000:6.2f}ms itl_p95={r['itl_p95']*1000:6.2f}ms fail={r['fail']}",
                                  flush=True)
                        else:
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:12s} FAILED", flush=True)

                # Paired per-pass diffs -- mean of per-pass %, not diff of
                # independently-taken medians.
                diffs = {k: [] for k in METRICS}
                for p in range(NPASS):
                    e = pass_results.get(("echo_full", p))
                    a = pass_results.get(("entropy_v6", p))
                    if e and a:
                        for k in METRICS:
                            if e[k] and a[k]:
                                diffs[k].append(100 * (a[k] - e[k]) / e[k])
                all_med[(n, rate)] = {k: statistics.mean(v) for k, v in diffs.items() if v}

                print(f"\n=== n={n} rate={rate}: entropy_v6 vs echo_full, PAIRED per-pass mean over {NPASS} passes ===", flush=True)
                for k in METRICS:
                    if diffs[k]:
                        sign = "+" if statistics.mean(diffs[k]) >= 0 else ""
                        print(f"  {k:12s} {sign}{statistics.mean(diffs[k]):.2f}%  (n={len(diffs[k])} passes)", flush=True)
                print(flush=True)

        print("\n=== FULL SUMMARY (Llama-3.1 / Alpaca): entropy_v6 vs echo_full ===", flush=True)
        header = f"{'n':>4} {'rate':>5} " + " ".join(f"{k:>12s}" for k in METRICS)
        print(header, flush=True)
        for n in NS:
            for rate in RATES:
                m = all_med.get((n, rate), {})
                row = f"{n:4d} {rate:5d} "
                row += " ".join(f"{m.get(k, float('nan')):+11.2f}%" if k in m else f"{'--':>12s}" for k in METRICS)
                print(row, flush=True)


asyncio.run(main())
