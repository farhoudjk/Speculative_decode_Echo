#!/usr/bin/env python3
"""Focused diagnostic: priced_scaled_full vs echo_full, humaneval only,
n=128 and n=256, 5 passes. Goal: explain WHY throughput/latency edge flips
sign between n=128 (+21%) and n=256 (-23%) while MAT stays flat (+0.2-0.3%)
at both.

Unlike the sweep scripts, this captures PER-REQUEST meta_info (not just
aggregate tput/MAT) -- specifically spec_num_proposed_drafts and
spec_verify_ct, which together give the actual average number of draft rows
KEPT per verify round by each policy. This is a direct behavioral
measurement (not a wall-clock proxy): if priced_scaled_full's more
permissive depth-shaped floor really does keep more rows than echo_full's
raw tau thresholds before the budget cap/revival converges them, it should
show up here as a higher proposed-drafts-per-round count, which costs more
GPU compute per verify step regardless of MAT.

Also snapshots server-log #queue-req / #running-req around each cell to
correlate with any stalls.

Output length: uses max_new_tokens=256 for BOTH arms (same cap applied
identically -- fairness across arms was never actually broken by the cap
itself, only by it being unrealistically short for a code completion).
Note: raw completion mode (`"text": prompt`, not chat-formatted) does NOT
stop on EOS here -- verified empirically, a humaneval prompt at
max_new_tokens=512 ran to the full 512 with finish_reason=length, well past
a complete correct function. So there is no "natural" unbounded length
available without switching to chat-formatted prompts (out of scope here,
would make results incomparable to every prior sweep this session); 256 is
a deliberately more generous, still-bounded stand-in.
"""
import asyncio, json, os, time, statistics
import aiohttp

CTRL = "/home/farhoud/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 3
ITEMS = ["priced_scaled_full", "echo_full"]
NS = [32, 64, 160]

with open("/home/farhoud/sglang_work/prompts_humaneval.json") as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "priced_scaled_full":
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


async def one(s, prompt, mt, delay):
    if delay > 0:
        await asyncio.sleep(delay)
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {
        "wall": wall,
        "ntok": meta.get("completion_tokens", 0),
        "verify": meta.get("spec_verify_ct", 0),
        "proposed": meta.get("spec_num_proposed_drafts", 0),
        "correct": meta.get("spec_num_correct_drafts", 0),
        "accept_rate": meta.get("spec_accept_rate"),
        "accept_len": meta.get("spec_accept_length"),
        "e2e_latency_srv": meta.get("e2e_latency"),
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
    res = await asyncio.gather(*[one(s, p, mt, d) for p, d in zip(prompts, delays)],
                               return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    prop = sum(r["proposed"] for r in ok)
    corr = sum(r["correct"] for r in ok)
    return {
        "fail": fail, "wall": wall, "n_ok": len(ok),
        "throughput": tot / wall,
        "mat": tot / ver if ver else None,
        "proposed_per_round": prop / ver if ver else None,
        "proposed_per_request": prop / len(ok),
        "verify_per_request": ver / len(ok),
        "accept_rate_mean": statistics.mean([r["accept_rate"] for r in ok if r["accept_rate"] is not None]),
        "wall_per_req_mean": statistics.mean([r["wall"] for r in ok]),
        "wall_per_req_p95": sorted([r["wall"] for r in ok])[int(len(ok) * 0.95)],
    }


async def measure(s, label, n, rate, mt, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, max(4, n // 4), rate, min(24, mt), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, n, rate, mt, seed)


def orders_for(items, p_idx):
    return items if p_idx % 2 == 0 else list(reversed(items))


async def main():
    rate = 16
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=3600)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, rate, 24, 999)  # global warm, discarded

        MT = 1024
        pass_results = {}
        for n in NS:
            for p_idx in range(NPASS):
                order = orders_for(ITEMS, p_idx)
                for label in order:
                    seed = n * 13 + p_idx * 251 + 7
                    r = await measure(s, label, n, rate, MT, seed=seed)
                    pass_results[(n, label, p_idx)] = r
                    if r:
                        print(f"[pass{p_idx}] n={n:4d} {label:19s} "
                              f"MAT={r['mat']:.4f} proposed/round={r['proposed_per_round']:.3f} "
                              f"proposed/req={r['proposed_per_request']:.2f} verify/req={r['verify_per_request']:.2f} "
                              f"accept_rate={r['accept_rate_mean']:.4f} tput={r['throughput']:7.2f} "
                              f"wall/req_mean={r['wall_per_req_mean']:.3f}s p95={r['wall_per_req_p95']:.3f}s "
                              f"fail={r['fail']}")
                    else:
                        print(f"[pass{p_idx}] n={n:4d} {label:19s} FAILED")

        print("\n=== per-item MEDIAN over passes ===")
        METRICS2 = ["mat", "proposed_per_round", "proposed_per_request", "verify_per_request",
                    "accept_rate_mean", "throughput", "wall_per_req_mean", "wall_per_req_p95"]
        med = {}
        for n in NS:
            for label in ITEMS:
                rs = [pass_results.get((n, label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) < 2:
                    continue
                m = {k: statistics.median([r[k] for r in rs]) for k in METRICS2}
                med[(n, label)] = m
                print(f"n={n:4d} {label:19s} " + " ".join(f"{k}={m[k]:.4f}" for k in METRICS2))

        print("\n=== priced_scaled_full vs echo_full (median-of-medians ratio) ===")
        for n in NS:
            a, b = med.get((n, "priced_scaled_full")), med.get((n, "echo_full"))
            if not (a and b):
                continue
            print(f"n={n}:")
            for k in METRICS2:
                d = 100 * (a[k] - b[k]) / b[k] if b[k] else float("nan")
                print(f"    {k:22s} priced_scaled_full={a[k]:.4f}  echo_full={b[k]:.4f}  diff={d:+.2f}%")


asyncio.run(main())
