#!/usr/bin/env python3
"""Full sweep at mt=1024 (ECHO-paper-scale output length), 1 pass, all 3
datasets, all 6 arms, ns=[32,64,128,160,256].

Why: mt=32 sweeps showed large per-pass throughput variance (CoV up to
~35% at n>=128) traced to WSL2/GPU-scheduling stalls, amplified by short
generations letting a single stall dominate a whole pass. mt=1024 dilutes
that (see diag_mt1024 runs on humaneval n=128/256: CoV dropped, no sign
flip, priced_scaled_full held a consistent +10% throughput edge over
echo_full both n). This extends that same mt=1024 setting to the full
arm/dataset/batch-size grid, 1 pass first (full grid at 3 passes would be
~3 days of continuous runtime).

Known issue: n=256 at mt=1024 showed ~55% request failures in the earlier
humaneval-only run (both arms equally) -- likely a real capacity limit
(--max-running-requests 320 / KV cache pressure at 1024-token outputs), not
noise. Proceeding anyway per explicit instruction; fail counts are printed
per cell so bad cells can be identified/filtered afterward.

Same connection-leak fix as prior sweeps: TCPConnector(force_close=True).
Run under `python3 -u` for live (unbuffered) progress.
"""
import asyncio, json, os, time, statistics
import aiohttp

CTRL = "/home/farhoud/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 1
MT = 1024

ITEMS = ["uniform", "echo_calibrated", "priced_best", "priced_scaled",
         "priced_scaled_full", "echo_full"]

DATASETS = {
    "gsm8k": "/home/farhoud/sglang_work/prompts_gsm8k.json",
    "alpaca": "/home/farhoud/sglang_work/prompts_alpaca.json",
    "humaneval": "/home/farhoud/sglang_work/prompts_humaneval.json",
}
POOLS = {k: json.load(open(v)) for k, v in DATASETS.items()}


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "uniform":
        base["mode"] = "uniform"
    elif label == "echo_calibrated":
        base["mode"] = "echo"
    elif label == "priced_best":
        base["mode"] = "priced"; base["tau_floor"] = 0.05
    elif label == "priced_scaled":
        base["mode"] = "priced_scaled"; base["floor_scale"] = 0.05
    elif label == "priced_scaled_full":
        base["mode"] = "priced_scaled_full"; base["floor_scale"] = 0.05
    elif label == "echo_full":
        base["mode"] = "echo_full"
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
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
            "verify": last.get("spec_verify_ct", 0)}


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
    return {
        "fail": fail, "wall": wall,
        "throughput": tot / wall, "mat": tot / ver if ver else None,
        "ttft_mean": sum(ttfts) / len(ttfts),
        "itl_mean_ms": 1000 * sum(itls) / len(itls) if itls else None,
        "e2e_mean": sum(e2es) / len(e2es), "e2e_p95": pct(e2es, .95),
    }


async def measure(s, label, pool, n, rate, mt, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, pool, max(4, n // 4), rate, 24, seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, pool, n, rate, mt, seed)


def orders_for(items, p_idx):
    return items if p_idx % 2 == 0 else list(reversed(items))


async def main():
    ns = [32, 64, 128, 160, 256]
    rate = 16
    METRICS = ["mat", "throughput", "itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"]
    LOWER_BETTER = {"itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"}

    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=5400)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, POOLS["humaneval"], 32, rate, 24, 999)  # global warm, discarded

        pass_results = {}
        for ds_name, pool in POOLS.items():
            for n in ns:
                for p_idx in range(NPASS):
                    order = orders_for(ITEMS, p_idx)
                    for label in order:
                        seed = hash((ds_name, n, p_idx)) & 0xFFFFFF
                        r = await measure(s, label, pool, n, rate, MT, seed=seed)
                        pass_results[(ds_name, n, label, p_idx)] = r
                        if r:
                            print(f"[{ds_name}][pass{p_idx}] n={n:4d} {label:19s} "
                                  f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                                  f"ITL={r['itl_mean_ms']:7.1f}ms TTFT={r['ttft_mean']:.3f}s "
                                  f"E2E={r['e2e_mean']:6.3f}s p95={r['e2e_p95']:6.3f}s fail={r['fail']}")
                        else:
                            print(f"[{ds_name}][pass{p_idx}] n={n:4d} {label:19s} FAILED")

        print("\n=== per-item MEDIAN over passes ===")
        med = {}
        for ds_name in POOLS:
            for n in ns:
                for label in ITEMS:
                    rs = [pass_results.get((ds_name, n, label, p)) for p in range(NPASS)]
                    rs = [r for r in rs if r]
                    if not rs:
                        continue
                    m = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
                    med[(ds_name, n, label)] = m
                    print(f"{ds_name:10s} n={n:4d} {label:19s} MAT={m['mat']:.4f} "
                          f"tput={m['throughput']:.2f} ITL={m['itl_mean_ms']:.1f}ms "
                          f"TTFT={m['ttft_mean']:.3f}s E2E={m['e2e_mean']:.3f}s p95={m['e2e_p95']:.3f}s")

        print("\n=== edge over echo_full ===")
        for ds_name in POOLS:
            for n in ns:
                print(f"{ds_name} n={n}:")
                for label in [x for x in ITEMS if x != "echo_full"]:
                    a = med.get((ds_name, n, label))
                    b = med.get((ds_name, n, "echo_full"))
                    if not (a and b):
                        continue
                    e = {}
                    for k in METRICS:
                        if not b[k]:
                            e[k] = float("nan")
                            continue
                        d = 100 * (a[k] - b[k]) / b[k]
                        e[k] = -d if k in LOWER_BETTER else d
                    print(f"    {label:19s} " + " ".join(f"{k}={e[k]:+6.2f}%" for k in METRICS))


asyncio.run(main())
