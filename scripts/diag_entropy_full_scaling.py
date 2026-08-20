#!/usr/bin/env python3
"""echo_full vs entropy_v1 at n=128, rate=16: real per-depth gate stats.

Answers "why did entropy_v1 beat echo_full by ~2.3% throughput at this
exact cell" with actual GATE_DEBUG_STATS numbers (kept/n per depth,
budget-exhaustion rate), not inference from the code alone. Same
per-run-isolated-stats pattern as diag_echo_full_scaling.py.

Requires: server launched with GATE_DEBUG_STATS=1 in its environment.
"""
import asyncio, json, os, random, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
STATS_PATH = os.environ.get("GATE_DEBUG_STATS_PATH", "/home/ubuntu/sglang_work/gate_debug_stats.json")
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
N = 128
RATE = 16
MT = 256

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "echo_full":
        base["mode"] = "echo_full"
    elif label == "entropy_v1":
        base["mode"] = "entropy_v1"
        base["entropy_lambda"] = 0.20
        base["tau_ratio"] = 0.10
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


def clear_stats():
    try:
        os.remove(STATS_PATH)
    except OSError:
        pass


def read_stats():
    try:
        with open(STATS_PATH) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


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
        "wall": wall, "ntok": meta.get("completion_tokens", 0),
        "verify": meta.get("spec_verify_ct", 0),
        "text": obj.get("text", ""), "prompt": prompt,
    }


async def run_cell(s, n, rate, mt, seed):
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
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    return {
        "fail": fail, "wall": wall,
        "throughput": tot / wall if wall else 0,
        "mat": tot / ver if ver else None,
        "samples": ok,
    }


def summarize_gate_stats(stats, mode):
    print(f"  --- gate stats for mode={mode} ---")
    for depth in range(8):
        key = f"{mode}|depth{depth}"
        if key not in stats:
            continue
        s = stats[key]
        calls = s["calls"]
        avg_n = s["sum_n"] / calls
        avg_kept_before_cap = s["sum_kept_before_cap"] / calls
        avg_kept_final = s["sum_kept_final"] / calls
        cap_bound_frac = s["cap_bound_calls"] / calls
        print(f"  depth{depth}: calls={calls:5d} avg_n={avg_n:7.2f} "
              f"avg_kept_before_cap={avg_kept_before_cap:7.2f} "
              f"(pass_rate={avg_kept_before_cap/avg_n:.3f}) "
              f"avg_kept_final={avg_kept_final:7.2f} "
              f"cap_bound_frac={cap_bound_frac:.3f}")
    for depth in range(8):
        k = f"{mode}#budget_exhausted|depth{depth}"
        if k in stats:
            print(f"  depth{depth} BUDGET EXHAUSTED: calls={stats[k]['calls']}")


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 16, 16, 24, 999)  # global warm, discarded

        results = {}
        for label in ["echo_full", "entropy_v1"]:
            set_arm(label)
            await asyncio.sleep(0.3)
            await flush(s)
            clear_stats()
            await run_cell(s, max(4, N // 4), RATE, min(24, MT), 5000)  # warmup, discarded
            clear_stats()
            r = await run_cell(s, N, RATE, MT, seed=42)
            print(f"[{label}] tput={r['throughput']:7.2f} mat={r['mat']:.3f} fail={r['fail']}")
            stats = read_stats()
            summarize_gate_stats(stats, label)
            results[label] = r
            print()

        print(f"=== throughput diff: entropy_v1 vs echo_full = "
              f"{100*(results['entropy_v1']['throughput']-results['echo_full']['throughput'])/results['echo_full']['throughput']:+.2f}% ===\n")

        # Print a few matched samples (same prompt index) side by side
        print("=== SAMPLE COMPARISON (same prompts, both arms) ===\n")
        e_samples = {r["prompt"]: r for r in results["echo_full"]["samples"]}
        n_samples = {r["prompt"]: r for r in results["entropy_v1"]["samples"]}
        common = [p for p in e_samples if p in n_samples][:5]
        for p in common:
            er, nr = e_samples[p], n_samples[p]
            print(f"PROMPT: {p[:80]}...")
            print(f"  echo_full:   wall={er['wall']:.3f}s ntok={er['ntok']} verify_rounds={er['verify']} "
                  f"tok/round={er['ntok']/er['verify'] if er['verify'] else 0:.2f}")
            print(f"  entropy_v1:  wall={nr['wall']:.3f}s ntok={nr['ntok']} verify_rounds={nr['verify']} "
                  f"tok/round={nr['ntok']/nr['verify'] if nr['verify'] else 0:.2f}")
            print()


asyncio.run(main())
