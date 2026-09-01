#!/usr/bin/env python3
"""Measure entropy_gate Strategy A, entropy_gate Strategy B (h_cutoff
raised to 1.55), static echo_full at budget_depth=9, and genuine no-spec
decoding, at N=16 concurrent requests, on 5 groups of REAL HumanEval
prompts built with NO entropy stratification at all (see
build_random_humaneval_bins.py -- pure random.seed(7) shuffle-and-slice
over the 256-prompt HumanEval pool, 13 prompts per group, matching the
per-cell prompt-pool size of every other N=16 sweep in this series but
NOT chosen for or labeled by entropy).

This is a natural-prompt sanity check: does the same A/B/bd9/no-spec
pattern seen on the synthetic entropy-stratified pool hold on ordinary,
unselected coding prompts?

Same N=16, NPASS=5 median-over-passes methodology as the main sweeps.
entropy_gate arms (A, B) and echo_full_bd9 run against the normal
speculative server (launch_server_llama31.sh); no-spec requires a
SEPARATE server session with no draft model loaded
(launch_server_llama31_nospec.sh) -- pass --nospec to measure that arm
against the no-spec server instead.
"""
import argparse
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
N = 16
MT = 256

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "random_humaneval_bins_5.json")) as f:
    GROUPS = json.load(f)["bins"]

SPEC_ARMS = ["entropy_gate_stratA", "entropy_gate_stratB_hc155", "echo_full_bd9"]
NOSPEC_ARMS = ["nospec"]


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_gate_stratA":
        base["mode"] = "entropy_gate"
        base["budget_depth"] = 8
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
        base["entropy_gate_h_cutoff"] = 1.35
        base["entropy_gate_bypass_enabled"] = True
        base["entropy_gate_warm_drafter_on_bypass"] = True
    elif label == "entropy_gate_stratB_hc155":
        base["mode"] = "entropy_gate"
        base["budget_depth"] = 8
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
        base["entropy_gate_h_cutoff"] = 1.55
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
            "mat": (tot / ver) if ver else None,
            "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None}


async def measure(s, label, prompts, seed, is_nospec):
    if not is_nospec:
        set_arm(label)
        await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, prompts, min(24, MT), seed + 5000)  # discarded warmup
    await flush(s)
    return await run_cell(s, prompts, MT, seed)


def orders_for(items, p_idx):
    rot = p_idx % len(items)
    return items[rot:] + items[:rot]


async def main(is_nospec):
    arms = NOSPEC_ARMS if is_nospec else SPEC_ARMS
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        if not is_nospec:
            set_arm(arms[-1]); await asyncio.sleep(0.5)
        await flush(s)
        await run_cell(s, GROUPS[0]["prompts"], 24, 999)  # global warm, discarded

        all_med = {}
        for g in GROUPS:
            group_idx = g["bin_idx"]
            prompts = g["prompts"]
            print(f"\n=== group {group_idx} (random HumanEval, no entropy label) ===", flush=True)
            pass_results = {}
            for p_idx in range(NPASS):
                order = orders_for(arms, p_idx)
                for label in order:
                    seed = hash((group_idx, label)) % 100000 + p_idx * 251
                    r = await measure(s, label, prompts, seed=seed, is_nospec=is_nospec)
                    pass_results[(label, p_idx)] = r
                    if r:
                        mat_str = f" MAT={r['mat']:.4f}" if r['mat'] is not None else ""
                        print(f"  [pass{p_idx}] {label:26s}{mat_str} tput={r['throughput']:7.2f} "
                              f"e2e_p50={r['e2e_p50']*1000:7.1f}ms fail={r['fail']}", flush=True)
                    else:
                        print(f"  [pass{p_idx}] {label:26s} FAILED", flush=True)

            med = {}
            for label in arms:
                rs = [pass_results.get((label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) >= 2:
                    keys = ["throughput", "e2e_p50"] + (["mat"] if rs[0]["mat"] is not None else [])
                    med[label] = {k: statistics.median([r[k] for r in rs]) for k in keys}
            all_med[group_idx] = med

            print(f"  group {group_idx} MEDIAN over {NPASS} passes:", flush=True)
            for label in arms:
                if label in med:
                    m = med[label]
                    mat_str = f" MAT={m['mat']:.4f}" if "mat" in m else ""
                    print(f"    {label:26s}{mat_str} tput={m['throughput']:7.2f} e2e_p50={m['e2e_p50']*1000:7.1f}ms", flush=True)

        print(f"\n=== FULL SUMMARY: 5 random HumanEval groups ({'no-spec' if is_nospec else 'spec arms'}, n=16, rate=0) ===", flush=True)
        header = f"{'grp':>3} " + " ".join(f"{a:>26s}" for a in arms)
        print(header, flush=True)
        for g in GROUPS:
            group_idx = g["bin_idx"]
            m = all_med.get(group_idx, {})
            row = f"{group_idx:3d} "
            row += " ".join(f"{m[a]['throughput']:26.1f}" if a in m else f"{'--':>26s}" for a in arms)
            print(row, flush=True)

        out_path = os.path.join(ROOT, "results",
                                 "random_humaneval_bins_nospec.json" if is_nospec else "random_humaneval_bins_a_b155_bd9.json")
        out = {"bins": [{"bin_idx": g["bin_idx"], "prompt_idxs": g["prompt_idxs"],
                          "results": all_med.get(g["bin_idx"], {})} for g in GROUPS]}
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nsaved to {out_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nospec", action="store_true", help="Measure the no-spec arm against a no-draft-model server")
    args = parser.parse_args()
    asyncio.run(main(args.nospec))
