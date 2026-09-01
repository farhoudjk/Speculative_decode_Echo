#!/usr/bin/env python3
"""Measure entropy_gate (Strategy B: warm_drafter_on_bypass=False, periodic
real probe every 4th bypassed step, entropy-scaled dwell) vs static
echo_full at budget_depth=5 and budget_depth=9, across the 45 entropy bins
(n=16, rate=0).

entropy_gate config (see sglang_budget_gate.py's field docstrings for the
full history/measurements behind each value):
  - entropy_gate_h_cutoff=1.35 (calibrated against real no-spec throughput)
  - entropy_gate_warm_drafter_on_bypass=False (Strategy B: skip the extra
    draft-model forward pass on bypassed steps, instead of Strategy A's
    always-warm approach which measured a real ~33-38% overhead vs no-spec)
  - entropy_gate_probe_interval=4 (every 4th bypassed step runs a REAL
    draft-model forward pass, refreshing the entropy signal -- fixes the
    lock-in/staleness that broke pure Strategy B; the target-vocab-entropy
    alternative was measured to correlate with mean_accept_len at only
    r=-0.243, far too weak, vs the draft's own top-k entropy at r=-0.854)
  - entropy_gate_bypass_dwell_steps=0 / _high=4 / _h_threshold=1.55
    (entropy-scaled dwell floor: a flat dwell measured to lose real
    throughput on one side of the entropy range no matter which single
    value was picked -- see a 5-bin sweep in results/dwell_sweep_5bin.log)

echo_full_bd5/bd9 are static (non-adaptive) baselines at two different
draft-tree budget depths, for comparing against entropy_gate's dynamic
behavior across the same entropy range.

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

ARMS = ["entropy_gate_stratB", "echo_full_bd5", "echo_full_bd9"]


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_gate_stratB":
        base["mode"] = "entropy_gate"
        base["budget_depth"] = 8
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
        base["entropy_gate_h_cutoff"] = H_CUTOFF
        base["entropy_gate_bypass_enabled"] = True
        base["entropy_gate_warm_drafter_on_bypass"] = False
        base["entropy_gate_probe_interval"] = 4
        base["entropy_gate_bypass_dwell_steps"] = 0
        base["entropy_gate_bypass_dwell_steps_high"] = 4
        base["entropy_gate_dwell_h_threshold"] = 1.55
    elif label == "echo_full_bd5":
        base["mode"] = "echo_full"
        base["budget_depth"] = 5
    elif label == "echo_full_bd9":
        base["mode"] = "echo_full"
        base["budget_depth"] = 9
    else:
        raise ValueError(label)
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
        set_arm("echo_full_bd9"); await asyncio.sleep(0.5); await flush(s)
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
                        print(f"[bin{bin_idx:2d} h={b['h_mean_mean']:.3f} pass{p_idx}] {label:20s} "
                              f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                              f"e2e_p50={r['e2e_p50']*1000:7.1f}ms fail={r['fail']}", flush=True)
                    else:
                        print(f"[bin{bin_idx:2d} pass{p_idx}] {label:20s} FAILED", flush=True)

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
                    print(f"  {label:20s} MAT={m['mat']:.4f} tput={m['throughput']:7.2f} "
                          f"e2e_p50={m['e2e_p50']*1000:7.1f}ms", flush=True)
            print(flush=True)

        print("\n=== FULL SUMMARY: entropy_gate Strategy B (scaled dwell) vs static echo_full bd5/bd9 across 45 entropy bins (n=16, rate=0) ===", flush=True)
        header = f"{'bin':>3} {'h_mean':>7} " + " ".join(f"{a:>20s}" for a in ARMS)
        print(header, flush=True)
        for b in BINS:
            bin_idx = b["bin_idx"]
            m = all_med.get(bin_idx, {})
            row = f"{bin_idx:3d} {b['h_mean_mean']:7.3f} "
            row += " ".join(f"{m[a]['throughput']:20.1f}" if a in m else f"{'--':>20s}" for a in ARMS)
            print(row, flush=True)

        out = {"bins": [{"bin_idx": b["bin_idx"], "h_mean_mean": b["h_mean_mean"],
                          "results": all_med.get(b["bin_idx"], {})} for b in BINS]}
        with open(os.path.join(ROOT, "results", "entropy_gate_stratB_vs_echo_bd_by_bin.json"), "w") as f:
            json.dump(out, f, indent=2)
        print("\nsaved to results/entropy_gate_stratB_vs_echo_bd_by_bin.json", flush=True)


asyncio.run(main())
