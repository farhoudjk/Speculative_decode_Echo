#!/usr/bin/env python3
"""Re-measure bin 21 (h_mean~1.481) at N=16 for entropy_gate Strategy B,
comparing entropy_gate_h_cutoff=1.35 (original, as swept in
entropy_gate_stratB_vs_echo_bd_by_bin.json) against h_cutoff=1.55.

Motivation: bin 21 was a notable dip in the original N=16 Strategy B
sweep (406.4 tok/s vs bd9's 490.1, a wider gap than neighboring bins)
-- checking whether raising B's own bypass-entry threshold to 1.55
(the value already used for the dwell-scaling threshold) changes that.

Same NPASS=5 median-over-passes methodology as the full sweep, but only
this one bin, both h_cutoff values, plus echo_full_bd9 for reference.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
N = 16
MT = 256
BIN_IDX = 21

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_45.json")) as f:
    BINS = json.load(f)

ARMS = ["entropy_gate_stratB_hc135", "entropy_gate_stratB_hc155", "echo_full_bd9"]


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label.startswith("entropy_gate_stratB"):
        base["mode"] = "entropy_gate"
        base["budget_depth"] = 8
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
        base["entropy_gate_h_cutoff"] = 1.35 if label.endswith("hc135") else 1.55
        base["entropy_gate_bypass_enabled"] = True
        base["entropy_gate_warm_drafter_on_bypass"] = False
        base["entropy_gate_probe_interval"] = 4
        base["entropy_gate_bypass_dwell_steps"] = 0
        base["entropy_gate_bypass_dwell_steps_high"] = 4
        base["entropy_gate_dwell_h_threshold"] = 1.55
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
        b = BINS[BIN_IDX]
        prompts = b["prompts"]
        print(f"=== bin {BIN_IDX} h_mean_mean={b['h_mean_mean']:.4f} ===", flush=True)

        set_arm("echo_full_bd9"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, prompts, 24, 999)  # warm, discarded

        pass_results = {}
        for p_idx in range(NPASS):
            order = orders_for(ARMS, p_idx)
            for label in order:
                seed = hash((BIN_IDX, label)) % 100000 + p_idx * 251
                r = await measure(s, label, prompts, seed=seed)
                pass_results[(label, p_idx)] = r
                if r:
                    print(f"[pass{p_idx}] {label:26s} MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                          f"e2e_p50={r['e2e_p50']*1000:7.1f}ms fail={r['fail']}", flush=True)
                else:
                    print(f"[pass{p_idx}] {label:26s} FAILED", flush=True)

        print(f"\n=== bin {BIN_IDX} MEDIAN over {NPASS} passes ===", flush=True)
        med = {}
        for label in ARMS:
            rs = [pass_results.get((label, p)) for p in range(NPASS)]
            rs = [r for r in rs if r]
            if len(rs) >= 2:
                med[label] = {k: statistics.median([r[k] for r in rs]) for k in ["mat", "throughput", "e2e_p50"]}
                m = med[label]
                print(f"  {label:26s} MAT={m['mat']:.4f} tput={m['throughput']:7.2f} e2e_p50={m['e2e_p50']*1000:7.1f}ms", flush=True)

        with open(os.path.join(ROOT, "results", "bin21_stratB_hc155.json"), "w") as f:
            json.dump({"bin_idx": BIN_IDX, "h_mean_mean": b["h_mean_mean"], "results": med}, f, indent=2)
        print("\nsaved to results/bin21_stratB_hc155.json", flush=True)


asyncio.run(main())
