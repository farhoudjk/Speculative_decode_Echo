#!/usr/bin/env python3
"""Measure entropy_gate (bypass enabled, h_cutoff=1.35) vs static echo_full
(bd8) throughput across the 45 entropy bins, n=16/rate=0 -- the real
performance test now that the atomic-state-switch redesign has eliminated
the crash class (see eagle_worker_v2.patched.py's entropy_gate branch for
the fix: apply_runtime_state atomically swaps speculative_num_draft_tokens
together with speculative_num_steps, closing the shape-mismatch bug the
first bypass implementation had).

h_cutoff=1.35 was corrected this session from an initial wrong value
(1.8222, calibrated against SGLang's internal trivial-verify path instead
of real no-spec decoding) -- see sglang_budget_gate.py's entropy_gate_
h_cutoff docstring. Real crossover against genuine no-spec throughput
(690.21 tok/s median, n=16, scripts/measure_nospec_throughput_n16.py) is
h~=1.348, oracle ceiling ~29.6%. This sweep measures how much of that
ceiling entropy_gate's live dynamic switching actually captures.

Same NPASS=5 median-over-passes methodology as every prior sweep in this
series.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
N = 16
MT = 256
H_CUTOFF = 1.35

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_45.json")) as f:
    BINS = json.load(f)

ARMS = ["echo_full_bd8", "entropy_gate"]


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_gate":
        base["mode"] = "entropy_gate"
        base["budget_depth"] = 8
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
        base["entropy_gate_h_cutoff"] = H_CUTOFF
        base["entropy_gate_bypass_enabled"] = True
    else:
        base["mode"] = "echo_full"
        base["budget_depth"] = 8
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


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
    return {"wall": wall, "e2e": meta.get("e2e_latency"),
            "ntok": meta.get("completion_tokens", 0), "verify": meta.get("spec_verify_ct", 0)}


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
    ver = sum(r["verify"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    return {"fail": fail, "throughput": tot / wall,
            "mat": tot / ver if ver else None,
            "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None}


async def measure(s, label, prompts, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, prompts, min(24, MT), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, prompts, MT, seed)


def orders_for(items, p_idx):
    rot = p_idx % len(items)
    return items[rot:] + items[:rot]


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("echo_full_bd8"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, BINS[len(BINS) // 2]["prompts"], 24, 999)  # global warm, discarded

        METRICS = ["mat", "throughput", "e2e_p50"]
        all_med = {}

        for b in BINS:
            bin_idx = b["bin_idx"]
            prompts = b["prompts"]
            pass_results = {}
            for p_idx in range(NPASS):
                order = orders_for(ARMS, p_idx)
                for label in order:
                    seed = hash((bin_idx, label)) % 100000 + p_idx * 251
                    r = await measure(s, label, prompts, seed=seed)
                    pass_results[(label, p_idx)] = r
                    if r:
                        print(f"[bin{bin_idx:2d} h={b['h_mean_mean']:.3f} pass{p_idx}] {label:16s} "
                              f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                              f"e2e_p50={r['e2e_p50']*1000:7.1f}ms fail={r['fail']}", flush=True)
                    else:
                        print(f"[bin{bin_idx:2d} pass{p_idx}] {label:16s} FAILED", flush=True)

            med = {}
            for label in ARMS:
                rs = [pass_results.get((label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) >= 2:
                    med[label] = {k: statistics.median([r[k] for r in rs]) for k in METRICS}
            all_med[bin_idx] = med

            best_tput_arm = max(med, key=lambda a: med[a]["throughput"]) if med else None
            print(f"\n=== bin {bin_idx} (h_mean~{b['h_mean_mean']:.3f}) MEDIAN over {NPASS} passes, "
                  f"best tput arm: {best_tput_arm} ===", flush=True)
            for label in ARMS:
                if label in med:
                    m = med[label]
                    print(f"  {label:16s} MAT={m['mat']:.4f} tput={m['throughput']:7.2f} "
                          f"e2e_p50={m['e2e_p50']*1000:7.1f}ms", flush=True)
            print(flush=True)

        print("\n=== FULL SUMMARY: entropy_gate (bypass enabled) vs static echo_full_bd8 across 45 entropy bins (n=16, rate=0) ===", flush=True)
        header = f"{'bin':>3} {'h_mean':>7} " + " ".join(f"{a:>16s}" for a in ARMS)
        print(header, flush=True)
        for b in BINS:
            bin_idx = b["bin_idx"]
            m = all_med.get(bin_idx, {})
            row = f"{bin_idx:3d} {b['h_mean_mean']:7.3f} "
            row += " ".join(f"{m[a]['throughput']:16.1f}" if a in m else f"{'--':>16s}" for a in ARMS)
            print(row, flush=True)

        out = {"bins": [{"bin_idx": b["bin_idx"], "h_mean_mean": b["h_mean_mean"],
                          "results": all_med.get(b["bin_idx"], {})} for b in BINS]}
        with open(os.path.join(ROOT, "results", "entropy_gate_vs_echo_full_by_bin.json"), "w") as f:
            json.dump(out, f, indent=2)
        print("\nsaved to results/entropy_gate_vs_echo_full_by_bin.json", flush=True)


asyncio.run(main())
