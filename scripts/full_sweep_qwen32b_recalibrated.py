"""Full recalibrated Qwen3-32B sweep: 5 datasets x N=[1,4,8,16,32,64] x 7
arms, using the session's two live recalibrations for entropy modes:
  - entropy_v6_h_ref = 1.7446 (measured median h_mean, n=6953 real decode
    steps, uniform mode, concurrent N=16 batches -- see
    docs/ENTROPY_CALIBRATION_METHOD.md)
  - entropy_gate_h_cutoff = 1.2 (measured via a real spec-vs-nospec cutoff
    sweep [1.2,1.4,1.5,1.6,1.7] at N=8 across all 5 datasets -- 1.2 won
    throughput on every dataset, monotonically, no crossover found in this
    range; see docs/ECHO_IMPLEMENTATION_NOTES.md / chat history for the
    full sweep table)

Groups per cell: 5 groups for N in {1,4,8}, 3 groups for N in {16,32,64} --
except mtbench (only 80 prompts total) which caps at however many
non-overlapping groups of size N actually fit (2 at N=32, 1 at N=64),
reported honestly rather than padded with repeated prompts.

Saves incrementally to results/full_sweep_qwen32b_<dataset>.json after
EVERY (N, arm) cell, and prints a "DATASET DONE" marker after each dataset
completes all N x arm cells, so an external process can poll for
per-dataset completion to update the HTML report incrementally.
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import time

import aiohttp

ROOT = "/home/ubuntu/projects/Speculative_decode_Echo"
CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
STEP_LOG_PATH = "/home/ubuntu/sglang_work/step_time_log.jsonl"
STEP_LOG_SENTINEL = "/home/ubuntu/sglang_work/step_time_log.enable"
TAU = "0:0.725,2:0.124,4:0.011"
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
H_REF = 1.7446
CUTOFF = 1.2
V6 = {"entropy_v6_h_ref": H_REF, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}

NPASS = 3
BATCH_SIZES = [1, 4, 8, 16, 32, 64]
DATASETS = {
    "humaneval": 64,
    "gsm8k": 256,
    "alpaca": 256,
    "cnn_dailymail": 256,
    "mtbench": 256,
}

ARMS = {
    "eagle3_vanilla": lambda: {**BASE, "mode": "uniform", "budget_depth": 8},
    "echo_full_bd8": lambda: {**BASE, "mode": "echo_full", "budget_depth": 8},
    "echo_full_bd2": lambda: {**BASE, "mode": "echo_full", "budget_depth": 2},
    "entropy_gate": lambda: {**BASE, **V6, "mode": "entropy_gate", "budget_depth": 8,
                              "entropy_gate_h_cutoff": CUTOFF, "entropy_gate_bypass_enabled": True},
    "entropy_gate_v4": lambda: {**BASE, **V6, "mode": "entropy_gate_v4", "budget_depth": 8,
                                 "entropy_gate_h_cutoff": CUTOFF, "entropy_gate_v4_h_cutoff": -1.0,
                                 "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_bypass_enabled": True},
    "entropy_gate_v5": lambda: {**BASE, **V6, "mode": "entropy_gate_v5", "budget_depth": 8,
                                 "entropy_gate_h_cutoff": CUTOFF, "entropy_gate_v4_h_cutoff": -1.0,
                                 "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v5_exit_window": 8,
                                 "entropy_gate_v5_exit_saturation": 0.75, "entropy_gate_bypass_enabled": True},
    "entropy_gate_v6": lambda: {**BASE, **V6, "mode": "entropy_gate_v6", "budget_depth": 8,
                                 "entropy_gate_h_cutoff": CUTOFF, "entropy_gate_v4_h_cutoff": -1.0,
                                 "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v6_exit_window": 8,
                                 "entropy_gate_bypass_enabled": True},
}

# eagle3_vanilla_depth2: REAL depth-2 tree (server launched with
# --speculative-num-steps=2, e.g. launch_server_qwen3_32b_depth2.sh), no
# gating -- structurally distinct from echo_full_bd2 (depth-8 tree,
# budget-starved) and from entropy_gate_v4/v5/v6 (dynamic depth-8<->depth-2
# switching). Requires its OWN server; not runnable via a control-file
# change against the normal depth-8 server the other 7 arms use. Kept in a
# separate dict, added into the same results files via --server depth2 so
# a single results/full_sweep_qwen32b_<dataset>.json ends up with all 8
# arms even though two different server processes had to produce them.
ARMS_DEPTH2 = {
    "eagle3_vanilla_depth2": lambda: {**BASE, "mode": "uniform", "budget_depth": 2},
}


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def groups_for(n_concurrent, n_prompts):
    target_groups = 5 if n_concurrent <= 8 else 3
    max_possible = max(n_prompts // n_concurrent, 1)
    n_groups = min(target_groups, max_possible)
    pool = list(range(n_prompts))
    rng = random.Random(101)
    rng.shuffle(pool)
    return [sorted(pool[i * n_concurrent:(i + 1) * n_concurrent]) for i in range(n_groups)]


async def flush(s):
    for _ in range(3):
        try:
            async with s.post("http://127.0.0.1:30000/flush_cache") as r:
                await r.text()
            await asyncio.sleep(1.0)
            return
        except aiohttp.ClientConnectionError:
            await asyncio.sleep(3)


async def one(s, prompt, mt):
    t0 = time.monotonic()
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {"wall": wall, "e2e": meta.get("e2e_latency"),
            "ntok": meta.get("completion_tokens", 0), "verify": meta.get("spec_verify_ct", 0)}


def line_count():
    if not os.path.exists(STEP_LOG_PATH):
        return 0
    with open(STEP_LOG_PATH) as f:
        return sum(1 for _ in f)


def read_lines_from(start_line):
    if not os.path.exists(STEP_LOG_PATH):
        return []
    with open(STEP_LOG_PATH) as f:
        lines = f.readlines()[start_line:]
    out = []
    for l in lines:
        l = l.strip()
        if not l:
            continue
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            continue
    return out


async def one_pass(s, prompts, mt):
    await flush(s)
    start_line = line_count()
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt) for p in prompts], return_exceptions=True)
    wall = time.monotonic() - t0
    steps = read_lines_from(start_line)
    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return {"error": "all requests failed", "fail": fail}
    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    # shrunk_frac: fraction of gate-instrumented decode steps that ran the
    # SHRUNK tree (entropy_gate_v4_shrunk_depth) instead of the normal
    # speculative_num_steps=8 tree -- needed to compute each arm's REAL
    # effective max depth for utilization, since v4/v5/v6 dynamically swap
    # tree shape per-step (not just budget) and a fixed max_depth=9
    # denominator is wrong for them. None for arms with no shrunk state
    # (the `shrunk` field is only ever written for entropy_gate_v4/v5/v6).
    shrunk_flags = [s.get("shrunk") for s in steps if s.get("shrunk") is not None]
    return {"fail": fail, "throughput": tot / wall, "mat": (tot / ver) if ver else None,
            "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
            "gate_steps": len(shrunk_flags),
            "shrunk_frac": (sum(1 for f in shrunk_flags if f) / len(shrunk_flags)
                            if shrunk_flags else None)}


async def measure(s, cfg, prompts, mt):
    _write(cfg)
    await asyncio.sleep(0.5)
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, mt)) for p in prompts], return_exceptions=True)
    passes = []
    for _ in range(NPASS):
        for attempt in range(3):
            try:
                r = await one_pass(s, prompts, mt)
                break
            except aiohttp.ClientConnectionError:
                await asyncio.sleep(5)
        else:
            r = {"error": "server disconnected after 3 retries"}
        if "error" in r:
            return r
        passes.append(r)

    def med(key):
        vals = [p[key] for p in passes if p.get(key) is not None]
        return statistics.median(vals) if vals else None

    gate_steps_total = sum(p.get("gate_steps") or 0 for p in passes)
    return {"fail": sum(p["fail"] for p in passes), "throughput": med("throughput"),
            "mat": med("mat"), "e2e_p50": med("e2e_p50"),
            "gate_steps": gate_steps_total or None, "shrunk_frac": med("shrunk_frac")}


async def run_dataset(s, ds_name, mt, arms, only_n=None):
    with open(os.path.join(ROOT, "prompts", f"prompts_{ds_name}.json")) as f:
        all_prompts = json.load(f)

    out_path = os.path.join(ROOT, "results", f"full_sweep_qwen32b_{ds_name}.json")
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)

    ns = [only_n] if only_n else BATCH_SIZES
    for n_concurrent in ns:
        n_key = str(n_concurrent)
        results.setdefault(n_key, {})
        groups = groups_for(n_concurrent, len(all_prompts))
        print(f"\n### {ds_name} N={n_concurrent} ({len(groups)} groups) ###", flush=True)
        for gi, idxs in enumerate(groups):
            g_key = str(gi)
            results[n_key].setdefault(g_key, {})
            prompts = [all_prompts[i] for i in idxs]
            for arm_name, cfg_fn in arms.items():
                if arm_name in results[n_key][g_key]:
                    continue  # resume support
                r = await measure(s, cfg_fn(), prompts, mt)
                results[n_key][g_key][arm_name] = r
                if "error" in r:
                    print(f"  N={n_concurrent} g{gi} {arm_name:20s} ERROR: {r['error']}", flush=True)
                else:
                    mat_str = f"{r['mat']:.4f}" if r['mat'] is not None else "n/a"
                    print(f"  N={n_concurrent} g{gi} {arm_name:20s} tput={r['throughput']:7.2f} tok/s  "
                          f"MAT={mat_str}  fail={r['fail']}", flush=True)
                with open(out_path + ".tmp", "w") as f:
                    json.dump(results, f, indent=2)
                os.replace(out_path + ".tmp", out_path)

    print(f"\n=== DATASET DONE: {ds_name} -> {out_path} ===", flush=True)
    return results


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()))
    parser.add_argument("--n", type=int, default=None, help="run only this batch size")
    parser.add_argument("--server", choices=["normal", "depth2"], default="normal",
                         help="normal: 7 arms against the depth-8 server (launch_server_qwen3_32b.sh). "
                              "depth2: eagle3_vanilla_depth2 only, against the real-depth-2 server "
                              "(launch_server_qwen3_32b_depth2.sh) -- results merge into the SAME "
                              "results/full_sweep_qwen32b_<dataset>.json files.")
    args = parser.parse_args()
    arms = ARMS if args.server == "normal" else ARMS_DEPTH2

    conn = aiohttp.TCPConnector(limit=128)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=7200)) as s:
        for ds_name in args.datasets:
            mt = DATASETS[ds_name]
            await run_dataset(s, ds_name, mt, arms, only_n=args.n)

    print("\n=== FULL SWEEP COMPLETE ===", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
