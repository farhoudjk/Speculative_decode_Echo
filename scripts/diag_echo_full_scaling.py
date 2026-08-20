#!/usr/bin/env python3
"""Isolate what actually happens inside echo_full's gate as batch size grows.

Question: echo_full uses ABSOLUTE per-depth thresholds (tau[depth], e.g.
depth 0: 0.725) -- the same cutoff regardless of batch size n. The hard
budget cap (K_max = n * budget_depth) scales WITH n, so naively both the
selection rule and the budget should scale together. But confidence
DISTRIBUTION shape can shift with n (more prompts -> wider spread of
easy/hard continuations in one batch), which the absolute threshold can't
see and the cap alone can't fix -- if it's the cap doing the real cutting at
high n (not the tau threshold), the "confidence-aware" part of echo_full is
mostly decorative there, and priced_v2's relative floor should be more
robust in exactly the way that matters.

Runs each n in its OWN server process invocation (fresh gate_debug_stats.json
per n, not cumulative across calls like earlier ad-hoc runs), so the
per-depth kept/n, cap_bound_calls, slack_calls counts are cleanly
attributable to that one batch size.

Requires: server launched with GATE_DEBUG_STATS=1 in its environment,
GATE_DEBUG_STATS_PATH pointed at a path this script also reads (default
/home/ubuntu/sglang_work/gate_debug_stats.json).
"""
import asyncio, json, os, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
STATS_PATH = os.environ.get("GATE_DEBUG_STATS_PATH", "/home/ubuntu/sglang_work/gate_debug_stats.json")
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["32", "64", "128", "256"])]
MT = 256

PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", "prompts_humaneval.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(mode):
    base = {"mode": mode, "budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05, "revival_scale": 0.20, "revival_frac": 0.5}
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


async def one(s, prompt, mt):
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "ntok": meta.get("completion_tokens", 0), "verify": meta.get("spec_verify_ct", 0)}


async def run_cell(s, n, mt):
    prompts = [POOL[i % len(POOL)] for i in range(n)]
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt) for p in prompts], return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    return {"fail": fail, "wall": wall, "throughput": tot / wall if wall else 0,
            "mat": tot / ver if ver else None}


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
              f"(tau_pass_rate={avg_kept_before_cap/avg_n:.3f}) "
              f"avg_kept_final={avg_kept_final:7.2f} "
              f"cap_bound_frac={cap_bound_frac:.3f}")
    # exhausted-budget calls (fallback to single best row)
    exh_key = f"{mode}#budget_exhausted|depth0"
    for depth in range(8):
        k = f"{mode}#budget_exhausted|depth{depth}"
        if k in stats:
            print(f"  depth{depth} BUDGET EXHAUSTED: calls={stats[k]['calls']}")


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 16, 24)  # global warm, discarded

        for n in NS:
            set_arm("echo_full")
            await asyncio.sleep(0.3)
            await flush(s)
            clear_stats()
            await run_cell(s, max(4, n // 4), min(24, MT))  # warmup, discarded, also cleared after
            clear_stats()
            r = await run_cell(s, n, MT)
            print(f"[n={n:4d}] tput={r['throughput']:7.2f} mat={r['mat']:.3f} fail={r['fail']}")
            stats = read_stats()
            summarize_gate_stats(stats, "echo_full")
            print()


asyncio.run(main())
