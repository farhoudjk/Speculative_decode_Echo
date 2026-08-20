#!/usr/bin/env python3
"""Measure ITL (inter-token latency) and e2e latency directly, not just
throughput/MAT -- the aggregate metrics used everywhere else in this repo.

Rationale: entropy_v3's narrow_width reshapes candidate PROBABILITY MASS
inside select_top_k_tokens' output, but that call always emits a
FIXED-SHAPE topk=8 tensor regardless of input confidence (confirmed by
reading eagle_worker_v2.patched.py:914 -- topk is a constant arg, not
data-dependent). So draft-forward FLOPs, target-model verify-batch shape,
and KV writes are identical between echo_full and entropy_v3 for a given
request -- there is no tensor-shape reduction, only a reselection of WHICH
candidates occupy the fixed slots. Throughput/MAT already showed no
significant difference; this script checks whether client-observed latency
(the thing a narrower/faster-feeling response would actually mean) tells a
different story, since a value-only reshape *could* in principle change
downstream kernel behavior (e.g. cache locality, branch prediction) even
without a shape change -- better to measure than assume either way.

Method: for each request, stream via SSE (stream=true) and record the
WALL-CLOCK arrival time of each chunk on the client side. ITL_i = arrival[i]
- arrival[i-1] (client-observed, includes real network/serialization
overhead, not just server-side compute -- this is what a user actually
feels). e2e_latency is read directly from the final chunk's meta_info
(server-measured, request_received_ts to response_sent_to_client_ts).

Same n x rate grid as diag_entropy_v3.py for direct comparability against
the throughput/MAT results already on record.
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
ITEMS = ["entropy_v3", "entropy_v2", "echo_full"]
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
    if label == "entropy_v3":
        base["mode"] = "entropy_v3"
        base["entropy_v3_h_threshold"] = 0.5
        base["entropy_v3_suppress_scale"] = 0.01
    elif label == "entropy_v2":
        base["mode"] = "entropy_v2"
        base["entropy_lambda"] = 0.20
        base["entropy_score_floor"] = -1.5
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
        "mean_itl": statistics.mean(itls) if itls else None,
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
    res = await asyncio.gather(*[one_stream(s, p, mt, d) for p, d in zip(prompts, delays)],
                               return_exceptions=True)
    ok = [r for r in res if r is not None and not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    all_itls = [x for r in ok for x in r["itls"]]
    return {
        "fail": fail,
        "n_ok": len(ok),
        "mean_ttft": statistics.mean(r["ttft"] for r in ok),
        "p50_e2e": statistics.median(r["e2e_latency"] for r in ok if r["e2e_latency"] is not None),
        "p95_e2e": (statistics.quantiles([r["e2e_latency"] for r in ok if r["e2e_latency"] is not None], n=20)[18]
                    if len(ok) >= 5 else max(r["e2e_latency"] for r in ok if r["e2e_latency"] is not None)),
        "mean_itl": statistics.mean(all_itls) if all_itls else None,
        "p50_itl": statistics.median(all_itls) if all_itls else None,
        "p95_itl": (statistics.quantiles(all_itls, n=20)[18] if len(all_itls) >= 20 else
                    (max(all_itls) if all_itls else None)),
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

        METRICS = ["mean_ttft", "p50_e2e", "p95_e2e", "mean_itl", "p50_itl", "p95_itl"]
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
                                  f"ttft={r['mean_ttft']*1000:6.1f}ms  "
                                  f"e2e_p50={r['p50_e2e']*1000:7.1f}ms e2e_p95={r['p95_e2e']*1000:7.1f}ms  "
                                  f"itl_mean={r['mean_itl']*1000:6.2f}ms itl_p95={r['p95_itl']*1000:6.2f}ms  "
                                  f"fail={r['fail']}")
                        else:
                            print(f"[n={n:3d} rate{rate:2d} pass{p_idx}] {label:12s} FAILED")

                med = {}
                for label in ITEMS:
                    rs = [pass_results.get((label, p)) for p in range(NPASS)]
                    rs = [r for r in rs if r]
                    if len(rs) < 2:
                        continue
                    med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
                all_med[(n, rate)] = med

                print(f"\n=== n={n} rate={rate} per-arm MEDIAN over {NPASS} passes ===")
                for label in ITEMS:
                    if label in med:
                        m = med[label]
                        print(f"{label:12s} ttft={m['mean_ttft']*1000:6.1f}ms "
                              f"e2e_p50={m['p50_e2e']*1000:7.1f}ms e2e_p95={m['p95_e2e']*1000:7.1f}ms "
                              f"itl_mean={m['mean_itl']*1000:6.2f}ms itl_p95={m['p95_itl']*1000:6.2f}ms")
                base = med.get("echo_full")
                if base:
                    for label in ["entropy_v3", "entropy_v2"]:
                        if label in med:
                            a = med[label]
                            d_e2e = 100 * (a["p50_e2e"] - base["p50_e2e"]) / base["p50_e2e"]
                            d_itl = 100 * (a["mean_itl"] - base["mean_itl"]) / base["mean_itl"]
                            print(f"  {label:12s} vs echo_full: e2e_p50={d_e2e:+.2f}%  mean_itl={d_itl:+.2f}%")
                print()

        print("\n=== SUMMARY: latency edge vs echo_full (negative = faster/better) ===")
        print(f"{'n':>4} {'rate':>5} {'arm':12s} {'e2e_p50_diff':>13} {'itl_mean_diff':>14}")
        for n in NS:
            for rate in RATES:
                med = all_med.get((n, rate), {})
                if "echo_full" not in med:
                    continue
                base = med["echo_full"]
                for label in ["entropy_v3", "entropy_v2"]:
                    if label not in med:
                        continue
                    a = med[label]
                    d_e2e = 100 * (a["p50_e2e"] - base["p50_e2e"]) / base["p50_e2e"]
                    d_itl = 100 * (a["mean_itl"] - base["mean_itl"]) / base["mean_itl"]
                    print(f"{n:4d} {rate:5d} {label:12s} {d_e2e:+12.2f}% {d_itl:+13.2f}%")


asyncio.run(main())
