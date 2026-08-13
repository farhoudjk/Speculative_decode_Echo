#!/usr/bin/env python3
"""Reproducibility check: is the n=64 throughput collapse for priced_scaled /
priced_scaled_full (seen in the last run) a real, batch-size-tied effect, or
did it just happen to land on n=64 that time by chance?

5 independent passes (not 3) at each of n=64/128/256, same 4 arms. If the
slowdown is a genuine property of n=64, priced_scaled/priced_scaled_full
should show it in most/all 5 passes AT n=64 specifically, and NOT wander to
a different batch size. If it's random noise, the "bad" batch size and the
"bad" arm should vary pass to pass with no fixed association.
"""
import asyncio, json, os, time, statistics
import aiohttp

CTRL = "/home/farhoud/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5

ITEMS = ["echo_full", "priced_best", "priced_scaled", "priced_scaled_full"]

with open("/home/farhoud/sglang_work/prompts_gsm8k.json") as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "echo_full":
        base["mode"] = "echo_full"
    elif label == "priced_best":
        base["mode"] = "priced"; base["tau_floor"] = 0.05
    elif label == "priced_scaled":
        base["mode"] = "priced_scaled"; base["floor_scale"] = 0.05
    elif label == "priced_scaled_full":
        base["mode"] = "priced_scaled_full"; base["floor_scale"] = 0.05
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
    return {
        "fail": fail, "wall": wall,
        "throughput": tot / wall, "mat": tot / ver if ver else None,
        "itl_mean_ms": 1000 * sum(itls) / len(itls) if itls else None,
    }


async def measure(s, label, n, rate, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, max(4, n // 4), rate, 24, seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, n, rate, 32, seed)


def orders_for(items, p_idx):
    return items if p_idx % 2 == 0 else list(reversed(items))


async def main():
    ns = [64, 128, 256]
    rate = 16

    conn = aiohttp.TCPConnector(limit=400)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, rate, 24, 999)  # global warm, discarded

        pass_results = {}
        for n in ns:
            for p_idx in range(NPASS):
                order = orders_for(ITEMS, p_idx)
                for label in order:
                    r = await measure(s, label, n, rate, seed=n * 13 + rate + p_idx * 251 + 7)
                    pass_results[(n, label, p_idx)] = r
                    if r:
                        print(f"[pass{p_idx}] n={n:4d} {label:19s} MAT={r['mat']:.4f} "
                              f"tput={r['throughput']:7.2f} ITL={r['itl_mean_ms']:7.1f}ms fail={r['fail']}")
                    else:
                        print(f"[pass{p_idx}] n={n:4d} {label:19s} FAILED")

        print("\n=== raw throughput across all 5 passes, per (n, arm) -- look for consistency ===")
        for n in ns:
            for label in ITEMS:
                vals = [pass_results[(n, label, p)]["throughput"]
                        for p in range(NPASS) if pass_results.get((n, label, p))]
                if not vals:
                    continue
                lo, hi = min(vals), max(vals)
                med = statistics.median(vals)
                print(f"n={n:4d} {label:19s} raw={[round(v,1) for v in vals]}  "
                      f"median={med:.1f}  range={lo:.1f}-{hi:.1f}  "
                      f"ratio_hi/lo={hi/lo:.2f}x")

        print("\n=== per-item MEDIAN over 5 passes ===")
        med = {}
        for n in ns:
            for label in ITEMS:
                rs = [pass_results.get((n, label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) < 3:
                    continue
                m = {"mat": statistics.median([r["mat"] for r in rs]),
                     "throughput": statistics.median([r["throughput"] for r in rs]),
                     "itl_mean_ms": statistics.median([r["itl_mean_ms"] for r in rs])}
                med[(n, label)] = m
                print(f"n={n:4d} {label:19s} MAT={m['mat']:.4f} tput={m['throughput']:.2f} "
                      f"ITL={m['itl_mean_ms']:.1f}ms")

        print("\n=== how many of the 5 passes did each priced_scaled* arm land BELOW echo_full's median throughput? ===")
        for n in ns:
            base_med = med.get((n, "echo_full"), {}).get("throughput")
            if base_med is None:
                continue
            for label in ["priced_best", "priced_scaled", "priced_scaled_full"]:
                vals = [pass_results[(n, label, p)]["throughput"]
                        for p in range(NPASS) if pass_results.get((n, label, p))]
                below = sum(1 for v in vals if v < base_med)
                print(f"n={n:4d} {label:19s} below echo_full median in {below}/{len(vals)} passes")


asyncio.run(main())
