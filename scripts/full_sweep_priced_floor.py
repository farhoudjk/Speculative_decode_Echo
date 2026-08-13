#!/usr/bin/env python3
"""Full-metrics tau_floor sweep for `priced` vs `echo_full`: MAT, throughput,
TTFT, ITL, E2E -- not MAT-only. Same drift-control design as
smoke_priced_scaled.py (per-arm discarded warmup + two interleaved passes),
extended to a floor grid. echo_full is included IN each pass's item list (not
measured once globally) so its edge vs each floor is always computed from a
same-pass, same-window reading -- that's what actually controls for the
session-drift artifact seen earlier, not the raw averaging.
"""
import asyncio, json, os, time
import aiohttp

CTRL = "/home/farhoud/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"

FLOORS = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25]
ITEMS = ["echo_full"] + [("priced", f) for f in FLOORS]

with open("/home/farhoud/sglang_work/prompts_gsm8k.json") as f:
    POOL = json.load(f)


def label_of(item):
    return "echo_full" if item == "echo_full" else f"priced_fl{item[1]:.2f}"


def set_arm(item):
    if item == "echo_full":
        cfg = {"mode": "echo_full", "budget_depth": 4, "tau": TAU,
               "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    else:
        _, fl = item
        cfg = {"mode": "priced", "budget_depth": 4, "tau": TAU,
               "mvss_quantile": 0.5, "tau_floor": fl, "floor_scale": 0.05}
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
            "correct": last.get("spec_num_correct_drafts", 0),
            "proposed": last.get("spec_num_proposed_drafts", 0)}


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
    ttfts = sorted(r["ttft"] for r in ok)
    e2es = sorted(r["e2e"] for r in ok)
    return {
        "n_ok": len(ok), "fail": fail, "wall": wall,
        "throughput": tot / wall, "mat": tot / ver if ver else None,
        "ttft_mean": sum(ttfts) / len(ttfts),
        "itl_mean_ms": 1000 * sum(itls) / len(itls) if itls else None,
        "e2e_mean": sum(e2es) / len(e2es), "e2e_p95": pct(e2es, .95),
    }


async def measure(s, item, n, rate, seed):
    set_arm(item)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, max(8, n // 4), rate, 24, seed + 5000)  # discarded per-arm warmup
    await flush(s)
    return await run_cell(s, n, rate, 32, seed)


async def main():
    ns = [32, 128]
    rate = 16

    conn = aiohttp.TCPConnector(limit=300)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=600)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, rate, 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput", "itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"]
        LOWER_BETTER = {"itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"}

        pass_results = {}  # (n, label, pass_idx) -> result
        for n in ns:
            for p_idx, order in enumerate([ITEMS, list(reversed(ITEMS))]):
                for item in order:
                    label = label_of(item)
                    r = await measure(s, item, n, rate, seed=n * 7 + rate + p_idx * 131)
                    pass_results[(n, label, p_idx)] = r
                    if r:
                        print(f"[pass{p_idx}] n={n:4d} {label:16s} MAT={r['mat']:.4f} "
                              f"tput={r['throughput']:7.2f} ITL={r['itl_mean_ms']:7.1f}ms "
                              f"TTFT={r['ttft_mean']:.3f}s E2E={r['e2e_mean']:6.3f}s fail={r['fail']}")
                    else:
                        print(f"[pass{p_idx}] n={n:4d} {label:16s} FAILED")

        print("\n=== per-item avg of two passes + pass-spread (drift flag, >15% = unstable) ===")
        avg = {}
        for n in ns:
            for item in ITEMS:
                label = label_of(item)
                r0, r1 = pass_results.get((n, label, 0)), pass_results.get((n, label, 1))
                if not (r0 and r1):
                    continue
                a = {k: (r0[k] + r1[k]) / 2 for k in METRICS}
                spread = {k: 100 * abs(r0[k] - r1[k]) / a[k] for k in METRICS}
                avg[(n, label)] = a
                flag = " <-- UNSTABLE" if max(spread.values()) > 15 else ""
                print(f"n={n:4d} {label:16s} " +
                      " ".join(f"{k}={a[k]:.3f}(+/-{spread[k]:.0f}%)" for k in METRICS) + flag)

        print("\n=== each floor's edge over echo_full, computed WITHIN each pass then averaged ===")
        for n in ns:
            print(f"n={n}:")
            for fl in FLOORS:
                label = f"priced_fl{fl:.2f}"
                edges = []
                for p_idx in (0, 1):
                    a = pass_results.get((n, label, p_idx))
                    b = pass_results.get((n, "echo_full", p_idx))
                    if not (a and b):
                        continue
                    e = {}
                    for k in METRICS:
                        d = 100 * (a[k] - b[k]) / b[k]
                        e[k] = -d if k in LOWER_BETTER else d
                    edges.append(e)
                if len(edges) != 2:
                    continue
                mean_e = {k: (edges[0][k] + edges[1][k]) / 2 for k in METRICS}
                spread_e = {k: abs(edges[0][k] - edges[1][k]) for k in METRICS}
                print(f"    floor={fl:.2f}  " +
                      " ".join(f"{k}={mean_e[k]:+6.2f}%(spr{spread_e[k]:.1f})" for k in METRICS))


asyncio.run(main())
