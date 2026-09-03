#!/usr/bin/env python3
"""Final paper N=16 experiment harness (N=16 variant of paper_n8_experiment.py).

8 arms x 5 datasets x models, all at N=16 concurrent, max_new_tokens=1024:
  - no-spec               (baseline for speedup)
  - echo_full_bd8         (BudgetGate revival mechanism, budget_depth=8)
  - eagle3_depth2         (real physical depth-2 tree, no gate)
  - eagle3_depth8         (real physical depth-8 tree, no gate)
  - entropy_gate
  - entropy_gate_v4
  - entropy_gate_v5       (exit_window=4 ONLY -- the sensitivity sweep's
                            best-performing window, not the v5 default of 8)
  - entropy_gate_v6

Datasets: humaneval, gsm8k, alpaca, cnn, mtbench.
Models: llama (Llama-3.1-8B), qwen (Qwen3-8B) -- selected via --model,
since each needs its own server binary launched separately by the caller.

Each arm group below needs a DIFFERENT server:
  - "nospec"  : launch_server_llama31_nospec.sh / launch_server_qwen3_8b_nospec_ctx4096.sh
  - "gate"    : launch_server_llama31.sh / launch_server_qwen3_8b_ctx4096.sh
                (echo_full_bd8, entropy_gate, entropy_gate_v4, entropy_gate_v5, entropy_gate_v6)
  - "depth2"  : launch_server_llama31_depth2.sh / launch_server_qwen3_8b_depth2.sh
  - "depth8"  : launch_server_llama31.sh (same server as "gate", uniform mode)
                / launch_server_qwen3_8b_depth8.sh (Qwen has its own,
                identical spec config to "gate" but run in uniform mode)

This script only measures whichever arm-group matches the CURRENTLY
RUNNING server, selected via --arm-group. Loop over datasets with --dataset
(or 'all' for all 5 in one server session, since arm-group determines the
server, not the dataset).

5 groups x 3 passes per cell (project's reduced convention for this
larger-scale sweep), seed=101, N=1 (first prompt of each 16-prompt group).

Results saved to results/paper_n16/{model}_{dataset}_{arm_group}.json.
"""
import argparse
import asyncio
import json
import os
import statistics
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
STEP_LOG_PATH = "/home/ubuntu/sglang_work/step_time_log.jsonl"
STEP_LOG_SENTINEL = "/home/ubuntu/sglang_work/step_time_log.enable"
TAU = "0:0.36,2:0.07,4:0.04"
URL = "http://127.0.0.1:30000/generate"
NPASS = 3
NUM_GROUPS = 5          # reduced from the project's usual 10, per this experiment's scale
N = 16                  # group CONTENT size, matches the project's N<=16 convention
N_CONCURRENT = 16
MT_BY_DATASET = {
    "humaneval": 64,
    "gsm8k": 256,
    "alpaca": 256,
    "cnn": 256,
    "mtbench": 256,
}
MT = 1024  # module-level default, overwritten per-dataset in run_one_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "paper_n16")
BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05, "min_active": 0}
V6_BY_MODEL = {
    # Recalibrated 2026-09-01 on this H100 NVL pod (median h_mean, n=10473
    # uniform-mode decode steps via scripts/calibrate_h_ref.py, 240 real
    # N-concurrent requests across humaneval/gsm8k/alpaca) -- was 1.372
    # (Qwen3-8B's legacy value, reused as a placeholder before this
    # recalibration). See results/feature_log.jsonl for the raw data.
    "llama": {"entropy_v6_h_ref": 1.6097, "entropy_v6_sensitivity": 0.5,
              "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5},
    "qwen": {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
             "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5},
    # DeepSeek-R1-Distill-Llama-8B's real measured h_mean median is 1.737
    # (results/feature_log_deepseek_calibration.json, n=13316 uniform-mode
    # rows via scripts/calibrate_h_ref.py) -- see that field's docstring in
    # sglang_budget_gate.py for why reusing Qwen3's 1.372 here would bias
    # entropy_v6-family modes toward the shallow/width branch on DeepSeek.
    "deepseek": {"entropy_v6_h_ref": 1.737, "entropy_v6_sensitivity": 0.5,
                 "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5},
    # qwen32b: freshly calibrated this session (median h_mean, n=12669
    # uniform-mode rows, via scripts/calibrate_h_ref.py) -- same constant
    # as paper_n1_experiment.py's V6_BY_MODEL["qwen32b"].
    "qwen32b": {"entropy_v6_h_ref": 1.5870, "entropy_v6_sensitivity": 0.5,
                "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5},
}
V6 = V6_BY_MODEL["llama"]  # module-level default, overwritten in main() from --model

# entropy_gate_h_cutoff is model-specific (see its docstring in
# sglang_budget_gate.py -- a break-even point between spec and no-spec
# throughput, not the same constant as entropy_v6_h_ref above). Llama's
# 1.35 was calibrated against a real no-spec-server crossover measurement
# (scripts/measure_nospec_throughput_n16.py + a 45-bin echo_full sweep).
# DeepSeek's 1.3 was calibrated this session via a direct 6-point
# throughput sweep (scripts/calibrate_deepseek_h_cutoff.py -- N=8,
# HumanEval+GSM8K+Alpaca mixed, 5 groups per cutoff; 1.3 gave the highest
# measured mean throughput of {1.2..1.7}, see
# results/deepseek_h_cutoff_calibration.json). Qwen reuses Llama's 1.35
# as an unvalidated approximation (not yet separately calibrated).
H_CUTOFF_BY_MODEL = {
    # llama: recalibrated 2026-09-01 on this H100 NVL pod via an 8-point
    # sweep (1.2-1.9, scripts/calibrate_llama_h_cutoff.py, N_CONCURRENT=8,
    # 5 groups/cutoff, results/llama_h_cutoff_calibration*.json) -- this is
    # the "maximize entropy_gate's own throughput" definition, NOT the
    # fuller real-nospec-server bin-crossover method the field's docstring
    # in sglang_budget_gate.py describes (that method was not rerun this
    # session; the old 1.35 below WAS derived that way, just on a
    # different, smaller-VRAM GPU). The swept curve was fairly flat
    # (720-767 tok/s across all 8 points); 1.9 was nominally best on that
    # sweep's own N_CONCURRENT=8 throughput metric, but running
    # entropy_gate_v5 end-to-end at N=16 with 1.9 made shrunk_frac collapse
    # to 0-8% (was 7-22% under the legacy 1.35), pushing v5's real
    # throughput BELOW plain eagle3_depth8 -- the gate barely ever fires.
    # 1.5 (also near the top of the flat sweep region) tested in the real
    # N=16 comparison too: shrunk_frac 6-11%, mean_tput=1544.85 tok/s,
    # mean_MAT=6.821 -- between 1.35 and 1.9 as expected, but still below
    # both the legacy 1.35 (1602 tok/s) and plain eagle3_depth8 (1593
    # tok/s). 1.2 also tested: shrunk_frac 6-16%, mean_tput=1543.19 tok/s,
    # mean_MAT=6.803 -- essentially identical to 1.5, not a monotonic
    # improvement. All three recalibrated points (1.2/1.5/1.9) underperform
    # the legacy 1.35 at N=16. Set back to 1.35 to test whether that edge
    # holds at N=32 too (see /workspace/run_v5_only_gate_n32.py).
    "llama": 1.35, "qwen": 1.35, "deepseek": 1.3,
    # qwen32b reused from paper_n1_experiment.py's H_CUTOFF_BY_MODEL (7-point
    # sweep at N=1, flat curve, 1.4 was the best point) -- not separately
    # recalibrated at N=16.
    "qwen32b": 1.4}
H_CUTOFF = H_CUTOFF_BY_MODEL["llama"]  # module-level default, overwritten in main() from --model

DATASET_FILES = {
    "humaneval": "prompts_humaneval.json",
    "gsm8k": "prompts_gsm8k.json",
    "alpaca": "prompts_alpaca.json",
    "cnn": "prompts_cnn_dailymail.json",
    "mtbench": "prompts_mtbench.json",
}
ALL_DATASETS = list(DATASET_FILES.keys())

ARM_GROUPS = {
    "nospec": ["nospec"],
    "gate": ["echo_full_bd8", "entropy_gate", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"],
    "depth2": ["eagle3_depth2"],
    "depth8": ["eagle3_depth8"],
}


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_arm(label):
    if label == "echo_full_bd8":
        _write({**BASE, "mode": "echo_full", "budget_depth": 8})
    elif label == "entropy_gate":
        _write({**BASE, **V6, "mode": "entropy_gate", "budget_depth": 8,
                "entropy_gate_h_cutoff": H_CUTOFF, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v4":
        _write({**BASE, **V6, "mode": "entropy_gate_v4", "budget_depth": 8,
                "entropy_gate_h_cutoff": H_CUTOFF, "entropy_gate_v4_h_cutoff": -1.0,
                "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v5":
        _write({**BASE, **V6, "mode": "entropy_gate_v5", "budget_depth": 8,
                "entropy_gate_h_cutoff": H_CUTOFF, "entropy_gate_v4_h_cutoff": -1.0,
                "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v5_exit_window": 4,
                "entropy_gate_v5_exit_saturation": 0.75, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v6":
        _write({**BASE, **V6, "mode": "entropy_gate_v6", "budget_depth": 8,
                "entropy_gate_h_cutoff": H_CUTOFF, "entropy_gate_v4_h_cutoff": -1.0,
                "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v6_exit_window": 8,
                "entropy_gate_bypass_enabled": True})
    elif label in ("eagle3_depth2", "eagle3_depth8"):
        # No BudgetGate selectivity -- the server's real fixed tree depth
        # IS the mechanism. uniform mode keeps every row (see
        # sglang_budget_gate.py: `if self.mode == "uniform": mask =
        # torch.ones(...)`), a true no-op at N=1 since budget_max
        # (batch*budget_depth=8) never binds a single row anyway.
        _write({**BASE, "mode": "uniform", "budget_depth": 8})
    else:
        raise ValueError(label)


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
        if not l.strip():
            continue
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            continue
    return out


async def one_pass(s, label, prompts, is_nospec, warm, mt):
    if not is_nospec and not warm:
        set_arm(label)
        await asyncio.sleep(0.5)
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
    h_vals = [st["h_mean"] for st in steps if st.get("h_mean") is not None]

    shrunk_flags = [st.get("shrunk") for st in steps if st.get("shrunk") is not None]

    return {
        "gate_steps": len(shrunk_flags),
        "shrunk_frac": (sum(1 for f in shrunk_flags if f) / len(shrunk_flags)
                        if shrunk_flags else None),
        "fail": fail,
        "throughput": tot / wall,
        "mat": (tot / ver) if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "h_mean_avg": statistics.mean(h_vals) if h_vals else None,
        "n_steps_logged": len(steps),
    }


async def measure(s, label, prompts, is_nospec, mt):
    if not is_nospec:
        set_arm(label)
        await asyncio.sleep(0.5)
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, mt)) for p in prompts], return_exceptions=True)
    await flush(s)

    passes = []
    for p_idx in range(NPASS):
        r = await one_pass(s, label, prompts, is_nospec, warm=True, mt=mt)
        if "error" in r:
            return r
        passes.append(r)

    def med(key):
        vals = [p[key] for p in passes if p.get(key) is not None]
        return statistics.median(vals) if vals else None

    return {
        "fail": sum(p["fail"] for p in passes),
        "throughput": med("throughput"),
        "mat": med("mat"),
        "e2e_p50": med("e2e_p50"),
        "h_mean_avg": med("h_mean_avg"),
        "n_steps_logged": sum(p["n_steps_logged"] for p in passes),
        "gate_steps": sum(p.get("gate_steps") or 0 for p in passes),
        "shrunk_frac": med("shrunk_frac"),
    }


def make_groups(all_prompts):
    import random as _random
    _rng = _random.Random(101)
    _pool = list(range(len(all_prompts)))
    _rng.shuffle(_pool)
    return [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]


async def run_one_dataset(s, model, dataset_name, arm_group, arms, is_nospec, all_results):
    with open(os.path.join(ROOT, "prompts", DATASET_FILES[dataset_name])) as f:
        all_prompts = json.load(f)
    groups = make_groups(all_prompts)
    mt = MT_BY_DATASET[dataset_name]

    all_results[dataset_name] = {}
    for gi, idxs in enumerate(groups):
        prompts = [all_prompts[i] for i in idxs[:N_CONCURRENT]]
        print(f"\n=== {model} {dataset_name} N=16 MT={mt} [{arm_group}] group {gi} (idx {idxs[0]}) ===", flush=True)
        all_results[dataset_name][gi] = {}
        for label in arms:
            for attempt in range(3):
                try:
                    r = await measure(s, label, prompts, is_nospec, mt)
                    break
                except aiohttp.ClientConnectionError as e:
                    print(f"  {label:20s} connection error (attempt {attempt+1}/3): {e} -- retrying", flush=True)
                    await asyncio.sleep(5.0)
            else:
                r = {"error": "server disconnected after 3 retries"}
            all_results[dataset_name][gi][label] = r
            if "error" in r:
                print(f"  {label:20s} ERROR: {r['error']}", flush=True)
            else:
                h_str = (f"h_avg={r['h_mean_avg']:.3f}" if r['h_mean_avg'] is not None else "h=n/a")
                mat_str = f"{r['mat']:.3f}" if r['mat'] is not None else "n/a"
                st = f"  shrunk={r['shrunk_frac']*100:.0f}%" if r.get("gate_steps") else ""
                print(f"  {label:20s} tput={r['throughput']:7.2f} tok/s  "
                      f"e2e_p50={r['e2e_p50']*1000:8.1f}ms  MAT={mat_str}  {h_str}  "
                      f"fail={r['fail']}{st}", flush=True)
        out_path = os.path.join(OUT_DIR, f"{model}_{dataset_name}_{arm_group}.json")
        with open(out_path, "w") as f:
            json.dump({"groups": groups, "results": all_results[dataset_name]}, f, indent=2)


async def main():
    global V6, H_CUTOFF
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["llama", "qwen", "deepseek", "qwen32b"], required=True)
    parser.add_argument("--arm-group", choices=list(ARM_GROUPS.keys()), required=True)
    parser.add_argument("--dataset", choices=ALL_DATASETS + ["all"], default="all")
    args = parser.parse_args()
    V6 = V6_BY_MODEL[args.model]
    H_CUTOFF = H_CUTOFF_BY_MODEL[args.model]
    print(f"[config] model={args.model} entropy_v6_h_ref={V6['entropy_v6_h_ref']} "
          f"entropy_gate_h_cutoff={H_CUTOFF}", flush=True)
    arms = ARM_GROUPS[args.arm_group]
    is_nospec = args.arm_group == "nospec"
    datasets = ALL_DATASETS if args.dataset == "all" else [args.dataset]

    os.makedirs(OUT_DIR, exist_ok=True)

    if not is_nospec and not os.path.exists(STEP_LOG_SENTINEL):
        print(f"WARNING: {STEP_LOG_SENTINEL} does not exist -- entropy/state will not be captured.", flush=True)

    conn = aiohttp.TCPConnector(limit=64, force_close=True)  # avoid stale pooled connections: SGLang's uvicorn keep-alive defaults to 5s (SGLANG_TIMEOUT_KEEP_ALIVE), shorter than aiohttp's 15s pool default -- root-caused after seeing "Server disconnected" errors recur even on a clean re-run
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for dataset_name in datasets:
            all_results = {}
            await run_one_dataset(s, args.model, dataset_name, args.arm_group, arms, is_nospec, all_results)
            print(f"\nsaved {dataset_name} -> results/paper_n16/{args.model}_{dataset_name}_{args.arm_group}.json", flush=True)


asyncio.run(main())
