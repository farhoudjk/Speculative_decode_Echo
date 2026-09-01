#!/usr/bin/env python3
"""Measure REAL no-spec (plain decode, no draft model) throughput per
entropy bin, matching the exact methodology of diag_entropy_gate_vs_
echo_full_by_bin.py (same 45 bins, n=16, NPASS=5 median-over-passes) so
all three baselines -- no-spec, echo_full, entropy_gate -- are directly
comparable on identical footing, not just an aggregate number for one arm.

Run against launch_server_llama31_nospec.sh (no --speculative-algorithm,
no draft model loaded at all). No arm-switching needed here (only one
config), unlike the spec-mode sweeps.
"""
import asyncio, json, os, statistics, time

import aiohttp

URL = "http://127.0.0.1:30000/generate"
N = 16
MT = 256
NPASS = 5

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_45.json")) as f:
    BINS = json.load(f)


async def one(s, prompt, mt):
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "e2e": meta.get("e2e_latency"),
            "ntok": meta.get("completion_tokens", 0)}


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def run_cell(s, prompts, mt, seed):
    import random
    rng = random.Random(seed)
    picks = [prompts[rng.randrange(len(prompts))] for _ in range(N)]
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt) for p in picks], return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return None
    tot = sum(r["ntok"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    return {"fail": fail, "throughput": tot / wall,
            "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None}


async def measure(s, prompts, seed):
    await flush(s)
    await run_cell(s, prompts, min(24, MT), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, prompts, MT, seed)


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await flush(s)
        await run_cell(s, BINS[len(BINS) // 2]["prompts"], 24, 999)  # global warm, discarded

        all_med = {}
        for b in BINS:
            bin_idx = b["bin_idx"]
            prompts = b["prompts"]
            pass_results = []
            for p_idx in range(NPASS):
                seed = hash((bin_idx, "nospec")) % 100000 + p_idx * 251
                r = await measure(s, prompts, seed=seed)
                pass_results.append(r)
                if r:
                    print(f"[bin{bin_idx:2d} h={b['h_mean_mean']:.3f} pass{p_idx}] nospec "
                          f"tput={r['throughput']:7.2f} e2e_p50={r['e2e_p50']*1000:7.1f}ms fail={r['fail']}", flush=True)
                else:
                    print(f"[bin{bin_idx:2d} pass{p_idx}] nospec FAILED", flush=True)

            rs = [r for r in pass_results if r]
            if len(rs) >= 2:
                med = {
                    "throughput": statistics.median([r["throughput"] for r in rs]),
                    "e2e_p50": statistics.median([r["e2e_p50"] for r in rs]),
                }
                all_med[bin_idx] = med
                print(f"=== bin {bin_idx} (h_mean~{b['h_mean_mean']:.3f}) MEDIAN over {NPASS} passes: "
                      f"tput={med['throughput']:.2f} e2e_p50={med['e2e_p50']*1000:.1f}ms ===\n", flush=True)

        print("\n=== FULL SUMMARY: real no-spec throughput across 45 entropy bins (n=16, rate=0) ===", flush=True)
        print(f"{'bin':>3} {'h_mean':>7} {'throughput':>12}", flush=True)
        for b in BINS:
            bin_idx = b["bin_idx"]
            m = all_med.get(bin_idx)
            tput_str = f"{m['throughput']:12.1f}" if m else f"{'--':>12s}"
            print(f"{bin_idx:3d} {b['h_mean_mean']:7.3f} {tput_str}", flush=True)

        out = {"bins": [{"bin_idx": b["bin_idx"], "h_mean_mean": b["h_mean_mean"],
                          "result": all_med.get(b["bin_idx"])} for b in BINS]}
        with open(os.path.join(ROOT, "results", "nospec_throughput_by_bin.json"), "w") as f:
            json.dump(out, f, indent=2)
        print("\nsaved to results/nospec_throughput_by_bin.json", flush=True)


asyncio.run(main())
