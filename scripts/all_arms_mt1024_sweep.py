#!/usr/bin/env python3
"""All-8-arms sweep at max_new_tokens=1024 on a concurrent batch of requests,
3 passes with interleaved arm order + outlier filtering, full metrics.

Adapted from scripts/full_sweep_datasets.py's request/measurement pattern
(concurrent asyncio.gather batch, streaming, cache flush + discarded warmup
per arm) and scripts/parse_sweep_results.py's outlier rule, scoped down to
ONE dataset (humaneval), ONE batch size -- a single-cell 3-pass comparison,
not the repo's full multi-dataset/multi-batch-size sweep.

IMPORTANT: a single sequential request has only ever 1 active draft row, so
BudgetGate.select()'s `n <= min_active` trivial-keep-everything path fires
at every depth and no arm can differ from any other (verified via
GATE_DEBUG_STATS=1 during development -- every call landed in
"#trivial_min_active"/"#budget_exhausted", never reaching the mode-specific
branch). Arms only diverge when multiple draft rows are actually competing
for shared budget, i.e. under real concurrency. Hence batch_size below.

Outlier handling (same rule as parse_sweep_results.py): per arm, flag a pass
as an outlier if its throughput falls outside median*[1/3, 3] of that arm's
own per-pass throughput values. Drop flagged passes before computing the
reported median. Never drop below 2 remaining passes.

priced_scaled_full (primary arm under test) and echo_full (baseline) are
measured first each pass; the remaining 6 arms follow for full-family
context. Arm order reverses on even/odd passes to control for any warm-up
or thermal drift across the run.
"""
import asyncio, json, os, statistics, time
import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
# Recalibrated for Llama-3.1-8B-Instruct + lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge.
# Original "0:0.725,2:0.124,4:0.011" was calibrated for Qwen3-8B; empirically
# (BUDGET_CONF_DUMP=1, uniform-mode sampling, n~310/depth) Llama-3.1's confidence
# sits much higher at deep draft steps -- old depth-4 threshold (0.011) was below
# Llama's own p10 (0.228) at that depth, i.e. barely filtering anything, while for
# Qwen3 it was documented as roughly the depth-4 MEDIAN. New values target the same
# percentile-rank intent at each significant depth against Llama's real distribution:
# depth0->p50 (0.894), depth2->p25 (0.194), depth4->p50 (0.367, matching the
# "median" intent behind the original depth-4 value).
TAU = "0:0.894,2:0.194,4:0.367"
MAX_NEW_TOKENS = int(os.environ.get("SDE_MT", "1024"))
BATCH_SIZE = int(os.environ.get("SDE_BATCH", "32"))
RATE = int(os.environ.get("SDE_RATE", "16"))  # requests/sec arrival (Poisson)
NPASS = int(os.environ.get("SDE_NPASS", "3"))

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

METRICS = ["mat", "mean_accept_length", "throughput", "itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"]
LOWER_BETTER = {"itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"}
OUTLIER_LO, OUTLIER_HI = 1 / 3, 3.0
MIN_KEPT = 2

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)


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
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


def pct(sv, q):
    if not sv:
        return float("nan")
    k = (len(sv) - 1) * q
    f = int(k); c = min(f + 1, len(sv) - 1)
    return sv[f] if f == c else sv[f] + (sv[c] - sv[f]) * (k - f)


async def one(s, prompt, mt, delay):
    if delay > 0:
        await asyncio.sleep(delay)
    t0 = time.monotonic()
    prev_t, prev_n, ttft = t0, 0, None
    itls, last = [], {}
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt},
                                 "stream": True}) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            now = time.monotonic()
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            meta = obj.get("meta_info", {})
            n = meta.get("completion_tokens")
            if n is None:
                continue
            last = meta
            d = n - prev_n
            if d <= 0:
                continue
            if ttft is None:
                ttft = now - t0
            else:
                itls.extend([(now - prev_t) / d] * d)
            prev_t, prev_n = now, n
    if ttft is None or prev_n == 0:
        raise RuntimeError("no tokens")
    return {"ttft": ttft, "e2e": time.monotonic() - t0, "itls": itls, "ntok": prev_n,
            "verify": last.get("spec_verify_ct", 0),
            "accept_len": last.get("spec_accept_length")}


async def run_cell(s, pool, n, rate, mt, seed):
    import random
    rng = random.Random(seed)
    delays, t = [], 0.0
    for _ in range(n):
        delays.append(t)
        if rate:
            t += rng.expovariate(rate)
    prompts = [pool[i % len(pool)] for i in range(n)]
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt, d) for p, d in zip(prompts, delays)],
                               return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    itls = sorted(v for r in ok for v in r["itls"])
    ttfts = sorted(r["ttft"] for r in ok)
    e2es = sorted(r["e2e"] for r in ok)
    accs = [r["accept_len"] for r in ok if r["accept_len"] is not None]
    return {
        "fail": fail, "wall": wall,
        "throughput": tot / wall,
        "mat": tot / ver if ver else None,
        "mean_accept_length": statistics.mean(accs) if accs else None,
        "ttft_mean": sum(ttfts) / len(ttfts),
        "itl_mean_ms": 1000 * sum(itls) / len(itls) if itls else None,
        "e2e_mean": sum(e2es) / len(e2es), "e2e_p95": pct(e2es, .95),
        "n_ok": len(ok),
    }


async def measure(s, pool, label, n, rate, mt, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, pool, max(4, n // 4), rate, min(mt, 64), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, pool, n, rate, mt, seed)


def orders_for(items, p_idx):
    return items if p_idx % 2 == 0 else list(reversed(items))


def filter_outliers(passes):
    """passes: list of per-pass result dicts (already dropped None/failed).
    Returns the kept subset per the median*[1/3,3] throughput rule."""
    if len(passes) < 3:
        return passes
    tputs = sorted(p["throughput"] for p in passes)
    med = tputs[len(tputs) // 2] if len(tputs) % 2 else (tputs[len(tputs)//2 - 1] + tputs[len(tputs)//2]) / 2
    kept = [p for p in passes if med * OUTLIER_LO <= p["throughput"] <= med * OUTLIER_HI]
    if len(kept) < MIN_KEPT:
        return passes
    return kept


async def main():
    pool = json.load(open(PROMPTS_PATH))
    conn = aiohttp.TCPConnector(limit=400)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=7200)) as s:
        pass_results = {label: [] for label in ARMS}

        for p_idx in range(NPASS):
            order = orders_for(ARMS, p_idx)
            print(f"\n--- pass {p_idx} (order: {order}) ---", flush=True)
            for label in order:
                seed = (hash(label) ^ (p_idx * 7919)) & 0xFFFFFF
                r = await measure(s, pool, label, BATCH_SIZE, RATE, MAX_NEW_TOKENS, seed=seed)
                if r:
                    pass_results[label].append(r)
                    print(f"[pass{p_idx}] {label:19s} MAT={r['mat']:.4f} accept_len={r['mean_accept_length']:.4f} "
                          f"tput={r['throughput']:7.2f}tok/s ITL={r['itl_mean_ms']:6.1f}ms "
                          f"TTFT={r['ttft_mean']:.3f}s E2E={r['e2e_mean']:.3f}s p95={r['e2e_p95']:.3f}s "
                          f"fail={r['fail']}/{BATCH_SIZE}", flush=True)
                else:
                    print(f"[pass{p_idx}] {label:19s} FAILED", flush=True)

        print(f"\n{'='*78}\nMEDIAN over {NPASS} passes (outliers dropped per median*[1/3,3] throughput rule)\n{'='*78}")
        med = {}
        for label in ARMS:
            passes = pass_results[label]
            if not passes:
                print(f"{label:19s} NO DATA")
                continue
            kept = filter_outliers(passes)
            dropped = len(passes) - len(kept)
            m = {k: statistics.median([p[k] for p in kept]) for k in METRICS}
            med[label] = m
            note = f"  (dropped {dropped} outlier pass{'es' if dropped != 1 else ''})" if dropped else ""
            print(f"{label:19s} MAT={m['mat']:.4f} accept_len={m['mean_accept_length']:.4f} "
                  f"tput={m['throughput']:7.2f}tok/s ITL={m['itl_mean_ms']:6.1f}ms "
                  f"TTFT={m['ttft_mean']:.3f}s E2E={m['e2e_mean']:.3f}s p95={m['e2e_p95']:.3f}s"
                  f"{note}")

        echo_full = med.get("echo_full")
        print(f"\n{'='*78}\nSUMMARY: edge vs echo_full (batch_size={BATCH_SIZE}, max_new_tokens={MAX_NEW_TOKENS}, humaneval, {NPASS}-pass median)\n{'='*78}")
        for label in ARMS:
            m = med.get(label)
            if not m:
                print(f"{label:19s} NO DATA")
                continue
            if not echo_full or label == "echo_full":
                print(f"{label:19s} MAT={m['mat']:.4f} accept_len={m['mean_accept_length']:.4f} "
                      f"tput={m['throughput']:7.2f}tok/s ITL={m['itl_mean_ms']:6.1f}ms "
                      f"TTFT={m['ttft_mean']:.3f}s E2E={m['e2e_mean']:.3f}s p95={m['e2e_p95']:.3f}s"
                      + ("  <- baseline" if label == "echo_full" else ""))
                continue
            edges = []
            for k in METRICS:
                base = echo_full[k]
                if not base:
                    continue
                d = 100 * (m[k] - base) / base
                if k in LOWER_BETTER:
                    d = -d  # flip sign so positive always = "better than baseline"
                edges.append(f"{k}={d:+.2f}%")
            print(f"{label:19s} MAT={m['mat']:.4f} accept_len={m['mean_accept_length']:.4f} "
                  f"tput={m['throughput']:7.2f}tok/s ITL={m['itl_mean_ms']:6.1f}ms "
                  f"TTFT={m['ttft_mean']:.3f}s E2E={m['e2e_mean']:.3f}s p95={m['e2e_p95']:.3f}s")
            print(f"{'':19s} edge vs echo_full: {', '.join(edges)}")

if __name__ == "__main__":
    asyncio.run(main())
