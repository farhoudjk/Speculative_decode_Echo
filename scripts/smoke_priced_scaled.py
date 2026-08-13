#!/usr/bin/env python3
"""priced_scaled vs echo_full vs plain priced -- drift-controlled comparison.

Lesson from the last smoke test: absolute throughput drifted ~30% across two
separate sessions at an IDENTICAL cell (uniform control arm), and rose
monotonically within a single run as later-tested arms benefited from more
accumulated warmup. That run is untrustworthy for absolute numbers.

Fix here: interleave arms in TWO passes with reversed order within each
(n, rate) cell, plus a short discarded warmup burst before every single
measured cell (not just once at the start). Report both passes and their
average; flag any metric whose two passes disagree by a lot as unstable
rather than silently averaging over real drift.
"""
import asyncio, json, os, time
import aiohttp

CTRL = "/home/farhoud/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"

# arm label -> (mode, extra control-json fields)
ARMS = {
    "echo_full":       {"mode": "echo_full"},
    "priced":          {"mode": "priced", "tau_floor": 0.02},
    "priced_scaled_05": {"mode": "priced_scaled", "floor_scale": 0.05},
    "priced_scaled_10": {"mode": "priced_scaled", "floor_scale": 0.10},
}

with open("/home/farhoud/sglang_work/prompts_gsm8k.json") as f:
    POOL = json.load(f)


def set_arm(label):
    cfg = {"mode": "uniform", "budget_depth": 4, "tau": TAU,
           "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    cfg.update(ARMS[label])
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.2)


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
        "proposed": sum(r["proposed"] for r in ok),
        "ttft_mean": sum(ttfts) / len(ttfts),
        "itl_mean_ms": 1000 * sum(itls) / len(itls) if itls else None,
        "e2e_mean": sum(e2es) / len(e2es), "e2e_p95": pct(e2es, .95),
    }


async def measure(s, label, n, rate, seed):
    set_arm(label)
    await asyncio.sleep(0.4)
    await flush(s)
    await run_cell(s, max(8, n // 4), rate, 24, seed + 5000)  # discarded per-arm warmup
    await flush(s)
    return await run_cell(s, n, rate, 32, seed)


async def main():
    labels = ["echo_full", "priced", "priced_scaled_05", "priced_scaled_10"]
    grid = [(32, 16), (128, 16)]

    conn = aiohttp.TCPConnector(limit=300)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=600)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.6); await flush(s)
        await run_cell(s, 32, 16, 24, 999)  # global warm, discarded

        passes = {}  # (n, label, pass_idx) -> result
        for n, rate in grid:
            for p_idx, order in enumerate([labels, list(reversed(labels))]):
                for label in order:
                    r = await measure(s, label, n, rate, seed=n * 7 + rate + p_idx * 131)
                    passes[(n, label, p_idx)] = r
                    if r:
                        print(f"[pass{p_idx}] n={n:4d} {label:18s} MAT={r['mat']:.4f} "
                              f"tput={r['throughput']:7.2f} ITL={r['itl_mean_ms']:7.1f}ms "
                              f"E2E={r['e2e_mean']:.3f}s fail={r['fail']}")
                    else:
                        print(f"[pass{p_idx}] n={n:4d} {label:18s} FAILED")

        print("\n=== per-arm avg of the two passes, with pass1-vs-pass2 %% spread (drift flag) ===")
        avg = {}
        for n, rate in grid:
            for label in labels:
                r0, r1 = passes.get((n, label, 0)), passes.get((n, label, 1))
                if not (r0 and r1):
                    continue
                a = {k: (r0[k] + r1[k]) / 2 for k in ("mat", "throughput", "itl_mean_ms", "e2e_mean")}
                avg[(n, label)] = a
                spread = {k: 100 * abs(r0[k] - r1[k]) / a[k] for k in a}
                flag = " <-- UNSTABLE" if max(spread.values()) > 15 else ""
                print(f"n={n:4d} {label:18s} MAT={a['mat']:.4f}(±{spread['mat']:.1f}%) "
                      f"tput={a['throughput']:.2f}(±{spread['throughput']:.1f}%) "
                      f"ITL={a['itl_mean_ms']:.1f}ms(±{spread['itl_mean_ms']:.1f}%) "
                      f"E2E={a['e2e_mean']:.3f}s(±{spread['e2e_mean']:.1f}%){flag}")

        print("\n=== each priced variant vs echo_full (positive = variant wins) ===")
        for n, rate in grid:
            base = avg.get((n, "echo_full"))
            if not base:
                continue
            print(f"n={n}:")
            for label in ["priced", "priced_scaled_05", "priced_scaled_10"]:
                a = avg.get((n, label))
                if not a:
                    continue
                dmat = 100 * (a["mat"] - base["mat"]) / base["mat"]
                dtput = 100 * (a["throughput"] - base["throughput"]) / base["throughput"]
                ditl = -100 * (a["itl_mean_ms"] - base["itl_mean_ms"]) / base["itl_mean_ms"]
                de2e = -100 * (a["e2e_mean"] - base["e2e_mean"]) / base["e2e_mean"]
                print(f"    {label:18s} MAT {dmat:+7.2f}%  tput {dtput:+7.2f}%  "
                      f"ITL {ditl:+7.2f}%  E2E {de2e:+7.2f}%")


asyncio.run(main())
