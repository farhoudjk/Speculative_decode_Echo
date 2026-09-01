#!/usr/bin/env python3
"""Re-run of diag_n1_per_request_trace.py's bins 8-14, but with Strategy
B's entropy_gate_h_cutoff raised to 1.55 (Strategy A stays at 1.35,
unchanged) -- testing whether raising B's bypass-ENTRY threshold reduces
the divergence from A seen in the original trace, where B was
systematically weaker than A on 39/39 individual prompts across bins
8-10 despite the bin's aggregate h_mean_mean sitting below the old
1.35 cutoff.

Rationale: those bins' AVERAGE h sits ~1.32-1.40, close enough to 1.35
that ordinary per-step entropy fluctuation (256 decode steps per
prompt) crosses the threshold often. Moving B's own threshold to 1.55 --
well above every bin's aggregate label in this range -- should make
transient per-step crossings much rarer for B specifically, without
touching A's already-validated 1.35.

Same per-request (not per-bin-median) methodology as the original trace:
runs every prompt once per arm and reports per-request MAT directly.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 256
H_CUTOFF_A = 1.35
H_CUTOFF_B = 1.55
BIN_IDXS = [8, 9, 10, 11, 12, 13, 14]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_45.json")) as f:
    BINS = json.load(f)

ARMS = ["entropy_gate_stratA", "entropy_gate_stratB_hc155"]


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    base["mode"] = "entropy_gate"
    base["budget_depth"] = 8
    base["entropy_v6_h_ref"] = 1.372
    base["entropy_v6_sensitivity"] = 0.5
    base["entropy_v6_depth_min_scale"] = 0.6
    base["entropy_v6_depth_max_scale"] = 1.5
    base["entropy_gate_bypass_enabled"] = True
    if label == "entropy_gate_stratA":
        base["entropy_gate_h_cutoff"] = H_CUTOFF_A
        base["entropy_gate_warm_drafter_on_bypass"] = True
    else:
        base["entropy_gate_h_cutoff"] = H_CUTOFF_B
        base["entropy_gate_warm_drafter_on_bypass"] = False
        base["entropy_gate_probe_interval"] = 4
        base["entropy_gate_bypass_dwell_steps"] = 0
        base["entropy_gate_bypass_dwell_steps_high"] = 4
        base["entropy_gate_dwell_h_threshold"] = 1.55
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
    ntok = meta.get("completion_tokens", 0)
    ver = meta.get("spec_verify_ct", 0)
    return {
        "wall": wall, "e2e": meta.get("e2e_latency"), "ntok": ntok, "verify": ver,
        "mat": (ntok / ver) if ver else None,
        "accept_len": meta.get("spec_accept_length"),
    }


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        set_arm("entropy_gate_stratA"); await asyncio.sleep(0.5); await flush(s)
        await one(s, BINS[len(BINS) // 2]["prompts"][0], 24)  # global warm, discarded

        all_results = {}
        for bin_idx in BIN_IDXS:
            b = BINS[bin_idx]
            prompts = b["prompts"]
            print(f"\n=== bin {bin_idx} (h_mean_mean={b['h_mean_mean']:.4f}, {len(prompts)} prompts) ===", flush=True)
            all_results[bin_idx] = {}
            for arm in ARMS:
                set_arm(arm)
                await asyncio.sleep(0.3)
                await flush(s)
                # discard warmup
                await one(s, prompts[0], min(24, MT))
                await flush(s)
                per_request = []
                for p_idx, prompt in enumerate(prompts):
                    r = await one(s, prompt, MT)
                    per_request.append(r)
                    mat_str = f"{r['mat']:.3f}" if r['mat'] else "--"
                    print(f"  [{arm:24s}] prompt{p_idx:2d} ntok={r['ntok']:3d} verify_ct={r['verify']:3d} "
                          f"MAT={mat_str:>6s} e2e={r['e2e']*1000:7.1f}ms", flush=True)
                mats = [r['mat'] for r in per_request if r['mat'] is not None]
                all_results[bin_idx][arm] = {
                    "mat_mean": statistics.mean(mats) if mats else None,
                    "mat_min": min(mats) if mats else None,
                    "mat_max": max(mats) if mats else None,
                    "mat_stdev": statistics.pstdev(mats) if len(mats) > 1 else None,
                    "per_request_mat": mats,
                }
                print(f"  --> {arm}: MAT mean={all_results[bin_idx][arm]['mat_mean']:.3f} "
                      f"min={all_results[bin_idx][arm]['mat_min']:.3f} "
                      f"max={all_results[bin_idx][arm]['mat_max']:.3f} "
                      f"stdev={all_results[bin_idx][arm]['mat_stdev']:.3f}", flush=True)

            print(f"\n  bin {bin_idx} summary: how many of {len(prompts)} prompts show MAT < 2.0 "
                  f"(i.e. spent meaningful time bypassed) per arm:", flush=True)
            for arm in ARMS:
                low_mat_count = sum(1 for m in all_results[bin_idx][arm]["per_request_mat"] if m < 2.0)
                print(f"    {arm:24s}: {low_mat_count}/{len(prompts)} prompts", flush=True)

            # direct per-prompt A vs B comparison, same shape as the
            # original trace's ratio analysis
            a_mats = all_results[bin_idx]["entropy_gate_stratA"]["per_request_mat"]
            b_mats = all_results[bin_idx]["entropy_gate_stratB_hc155"]["per_request_mat"]
            ratios = [b / a for a, b in zip(a_mats, b_mats)]
            b_ge_a = sum(1 for r in ratios if r >= 1.0)
            print(f"  bin {bin_idx}: B/A ratio min={min(ratios):.3f} max={max(ratios):.3f} "
                  f"mean={statistics.mean(ratios):.3f} -- B>=A on {b_ge_a}/{len(ratios)} prompts", flush=True)

        with open(os.path.join(ROOT, "results", "n1_per_request_trace_b155.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        print("\nsaved to results/n1_per_request_trace_b155.json", flush=True)


asyncio.run(main())
