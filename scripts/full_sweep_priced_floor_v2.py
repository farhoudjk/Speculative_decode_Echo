#!/usr/bin/env python3
"""Narrow, 3-pass refinement of the tau_floor sweep around the 0.05 optimum
found in round 1. Same drift-control design (per-arm discarded warmup,
interleaved order reversal), but 3 passes instead of 2 and MEDIAN aggregation
instead of mean -- round 1 showed one pathological stall (echo_full at n=128,
one pass: 14.2 tok/s vs a normal 63-149 tok/s range) can single-handedly
wreck a 2-pass mean. Median with 3 points shrugs off exactly one outlier.
"""
import asyncio, json, os, time, statistics
import aiohttp

CTRL = "/home/farhoud/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"

FLOORS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
ITEMS = ["echo_full"] + [("priced", f) for f in FLOORS]
NPASS = 3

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


def orders_for(items, p_idx):
    # pass0: forward, pass1: reversed, pass2: forward again (independent draw)
    return items if p_idx in (0, 2) else list(reversed(items))


async def main():
    ns = [32, 128]
    rate = 16
    METRICS = ["mat", "throughput", "itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"]
    LOWER_BETTER = {"itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"}

    conn = aiohttp.TCPConnector(limit=300)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=900)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, rate, 24, 999)  # global warm, discarded

        pass_results = {}  # (n, label, pass_idx) -> result
        for n in ns:
            for p_idx in range(NPASS):
                order = orders_for(ITEMS, p_idx)
                for item in order:
                    label = label_of(item)
                    r = await measure(s, item, n, rate, seed=n * 7 + rate + p_idx * 131 + 17)
                    pass_results[(n, label, p_idx)] = r
                    if r:
                        print(f"[pass{p_idx}] n={n:4d} {label:16s} MAT={r['mat']:.4f} "
                              f"tput={r['throughput']:7.2f} ITL={r['itl_mean_ms']:7.1f}ms "
                              f"TTFT={r['ttft_mean']:.3f}s E2E={r['e2e_mean']:6.3f}s fail={r['fail']}")
                    else:
                        print(f"[pass{p_idx}] n={n:4d} {label:16s} FAILED")

        print("\n=== per-item MEDIAN over 3 passes (robust to a single outlier pass) ===")
        med = {}
        for n in ns:
            for item in ITEMS:
                label = label_of(item)
                rs = [pass_results.get((n, label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) < 2:
                    continue
                m = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
                med[(n, label)] = m
                vals_tput = [round(r["throughput"], 1) for r in rs]
                print(f"n={n:4d} {label:16s} MAT={m['mat']:.4f} tput_med={m['throughput']:.2f} "
                      f"(raw={vals_tput}) ITL_med={m['itl_mean_ms']:.1f}ms E2E_med={m['e2e_mean']:.3f}s")

        print("\n=== each floor's MEDIAN edge over echo_full (per-pass edge, then median across passes) ===")
        for n in ns:
            print(f"n={n}:")
            for fl in FLOORS:
                label = f"priced_fl{fl:.2f}"
                per_pass_edges = []
                for p_idx in range(NPASS):
                    a = pass_results.get((n, label, p_idx))
                    b = pass_results.get((n, "echo_full", p_idx))
                    if not (a and b):
                        continue
                    e = {}
                    for k in METRICS:
                        d = 100 * (a[k] - b[k]) / b[k]
                        e[k] = -d if k in LOWER_BETTER else d
                    per_pass_edges.append(e)
                if len(per_pass_edges) < 2:
                    continue
                med_e = {k: statistics.median([e[k] for e in per_pass_edges]) for k in METRICS}
                print(f"    floor={fl:.2f}  " +
                      " ".join(f"{k}={med_e[k]:+6.2f}%" for k in METRICS))


asyncio.run(main())
