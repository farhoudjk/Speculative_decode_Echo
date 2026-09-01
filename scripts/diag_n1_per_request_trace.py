#!/usr/bin/env python3
"""Diagnostic: at n=1, capture each INDIVIDUAL request's realized
mean_accept_len (MAT) and spec_verify_ct for entropy_gate Strategy A and
Strategy B, across every prompt in a handful of bins straddling
h_cutoff=1.35 -- to see directly how much a single request's OWN entropy
trajectory can drift from the bin's aggregate h_mean_mean label, and
where bypass (and thus A/B divergence) is actually triggering.

Motivation: the n=1 throughput sweep (diag_n1_gate_a_b_bd9_by_bin.py)
showed entropy_gate Strategy A and Strategy B producing very different
per-pass results even in bins labeled BELOW h_cutoff (e.g. bin 10,
h_mean_mean=1.348, MAT swinging 66.6-109.9 tok/s across passes for
Strategy B alone) -- meaning individual prompts within that bin are
crossing h_cutoff mid-generation even though the bin's own AVERAGE
(over ~13 different prompts, each averaged over up to 256 decode steps)
sits just under it. At n=16 those per-prompt swings get smoothed out by
the batch; at n=1 they don't.

Runs each of a bin's individual prompts ONCE per arm (no NPASS median --
this is about seeing per-request variance, not a clean aggregate) and
prints per-request MAT/verify_ct/e2e directly.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 256
H_CUTOFF = 1.35
BIN_IDXS = [8, 9, 10, 11, 12, 13, 14]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_45.json")) as f:
    BINS = json.load(f)

ARMS = ["entropy_gate_stratA", "entropy_gate_stratB"]


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    base["mode"] = "entropy_gate"
    base["budget_depth"] = 8
    base["entropy_v6_h_ref"] = 1.372
    base["entropy_v6_sensitivity"] = 0.5
    base["entropy_v6_depth_min_scale"] = 0.6
    base["entropy_v6_depth_max_scale"] = 1.5
    base["entropy_gate_h_cutoff"] = H_CUTOFF
    base["entropy_gate_bypass_enabled"] = True
    if label == "entropy_gate_stratA":
        base["entropy_gate_warm_drafter_on_bypass"] = True
    else:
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
                    print(f"  [{arm:20s}] prompt{p_idx:2d} ntok={r['ntok']:3d} verify_ct={r['verify']:3d} "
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
                print(f"    {arm:20s}: {low_mat_count}/{len(prompts)} prompts", flush=True)

        with open(os.path.join(ROOT, "results", "n1_per_request_trace.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        print("\nsaved to results/n1_per_request_trace.json", flush=True)


asyncio.run(main())
