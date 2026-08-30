#!/usr/bin/env python3
"""Final N=1 experiments for Llama-3.3-70B-Instruct on this pod (sglang
0.5.10, EAGLEWorker port -- mvss_ext/eagle_worker_sglang0510.patched.py).

Arms (7 total, one server config each -- see --server-mode):
  - depth8:  genuine static depth-8 tree, EVERY decode step (launch_server_
             llama33_70b.sh). This is also the "gate" server's underlying
             launch config, so --server-mode gate reuses it.
  - depth2:  genuine static depth-2 tree, EVERY decode step (launch_server_
             llama33_70b_depth2.sh) -- NOT entropy_gate_v4's shrunk state
             (which only shrinks above the entropy cutoff); this is
             unconditional depth-2, the whole run.
  - gate:    entropy_gate, entropy_gate_v4, entropy_gate_v5 (exit_window=4,
             per explicit instruction -- NOT the repo's original default of
             8), entropy_gate_v6 all measured against the SAME depth8-
             launched server (control-file mode switch between them).
  - nospec:  genuine no-spec decoding (launch_server_llama33_70b_nospec.sh),
             the throughput denominator for the speedup metric.

echo_full_bd2/echo_full_bd8 are DELIBERATELY EXCLUDED (per instruction) --
this port does not implement echo_full's row-budget mechanism, so those
labels would only ever duplicate the depth8 arm.

Datasets: all 5 (humaneval, gsm8k, alpaca, cnn_dailymail, mtbench), looped
via --dataset. max_new_tokens=1024 for all of them at N=1 (per instruction --
other batch sizes will use different mt, not yet specified).

Metrics computed per arm per dataset (5-group x NPASS=3 median methodology,
same as the repo's existing smoke_*.py scripts):
  - throughput (tok/s)
  - speedup = throughput / nospec_throughput (same dataset, filled in during
    aggregation once nospec_throughput is known -- see aggregate_results.py)
  - MAT (mean accepted tokens per verify step)
  - utilization = MAT / effective_tree_depth, where effective_tree_depth is:
      depth8 arm: 8 (static)
      depth2 arm: 2 (static)
      entropy_gate arm: 8 (bypass steps have no tree at all -- AGENT_SETUP.md's
        formula treats entropy_gate identically to echo_full_bd8/depth8 here,
        since bypass replaces the tree with a single bonus token, not a
        shallower tree -- MAT itself already reflects the bypass steps'
        effectively-1 acceptance)
      v4/v5/v6 arms: blended by the arm's own measured shrunk_frac
        (shrunk_frac * 2 + (1 - shrunk_frac) * 8), per AGENT_SETUP.md section 4
  - e2e_p50 (ms)

Results land in results/final_experiments/n1/<dataset>_<server_mode>.json.
Run once per --server-mode (4 separate server launches total: depth8 [also
serves entropy_gate/v4/v5/v6 since they only switch via control file],
depth2, nospec), looping --dataset for each. See run_final_experiments_n1.sh
for the full orchestration (server launch/wait/measure/kill per mode).
"""
import argparse
import asyncio
import json
import os
import statistics
import time

import aiohttp

CTRL = "/root/sglang_work/budget_control.json"
STEP_LOG_PATH = "/root/sglang_work/step_time_log.jsonl"
STEP_LOG_SENTINEL = "/root/sglang_work/step_time_log.enable"
N = 16  # group CONTENT size, same convention as the repo's existing scripts
N_CONCURRENT = 1
NPASS = 3
NUM_GROUPS = 5  # reduced from the repo's usual 10, per explicit request
URL = "http://127.0.0.1:30000/generate"
MT = 1024  # per explicit instruction, N=1 config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASETS = ["humaneval", "gsm8k", "alpaca", "cnn_dailymail", "mtbench"]

GATE_ARMS = ["entropy_gate", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"]
STATIC_ARMS = {"depth8": "depth8", "depth2": "depth2"}


def _write_ctrl(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_gate_arm(label):
    if label == "entropy_gate":
        _write_ctrl({"mode": "entropy_gate", "entropy_gate_h_cutoff": 1.35,
                     "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v4":
        _write_ctrl({"mode": "entropy_gate_v4", "entropy_gate_h_cutoff": 1.35,
                     "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v5":
        # exit_window=4, NOT the repo's original default of 8 -- explicit instruction.
        _write_ctrl({"mode": "entropy_gate_v5", "entropy_gate_h_cutoff": 1.35,
                     "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v5_exit_window": 4,
                     "entropy_gate_v5_exit_saturation": 0.75, "entropy_gate_bypass_enabled": True})
    elif label == "entropy_gate_v6":
        _write_ctrl({"mode": "entropy_gate_v6", "entropy_gate_h_cutoff": 1.35,
                     "entropy_gate_v4_shrunk_depth": 2, "entropy_gate_v6_exit_window": 8,
                     "entropy_gate_bypass_enabled": True})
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


async def one_pass(s, label, prompts, is_gate, warm):
    if is_gate and not warm:
        set_gate_arm(label)
        await asyncio.sleep(0.5)
    await flush(s)
    start_line = line_count()
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, MT) for p in prompts], return_exceptions=True)
    wall = time.monotonic() - t0
    steps = read_lines_from(start_line) if is_gate else []

    ok = [r for r in res if not isinstance(r, Exception)]
    fail = len(res) - len(ok)
    if not ok:
        return {"error": "all requests failed", "fail": fail}

    tot = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    h_vals = [row["h_mean"] for row in steps if row.get("h_mean") is not None]

    shrink_key_map = {"entropy_gate_v4": "v4_shrink", "entropy_gate_v5": "v5_shrink",
                       "entropy_gate_v6": "v6_shrink"}
    shrink_key = shrink_key_map.get(label)
    shrunk_flags = [row.get(shrink_key) for row in steps if shrink_key and row.get(shrink_key) is not None]

    return {
        "gate_steps": len(shrunk_flags),
        "shrunk_frac": (sum(1 for f in shrunk_flags if f) / len(shrunk_flags) if shrunk_flags else None),
        "fail": fail,
        "throughput": tot / wall,
        "mat": (tot / ver) if ver else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "h_mean_avg": statistics.mean(h_vals) if h_vals else None,
        "n_steps_logged": len(steps),
    }


async def measure(s, label, prompts, is_gate):
    if is_gate:
        set_gate_arm(label)
        await asyncio.sleep(0.5)
    await flush(s)
    _ = await asyncio.gather(*[one(s, p, min(24, MT)) for p in prompts], return_exceptions=True)
    await flush(s)

    passes = []
    for p_idx in range(NPASS):
        r = await one_pass(s, label, prompts, is_gate, warm=True)
        if "error" in r:
            return r
        passes.append(r)

    def med(key):
        vals = [p[key] for p in passes if p.get(key) is not None]
        return statistics.median(vals) if vals else None

    depth = None
    if label == "depth8":
        depth = 8.0
    elif label == "depth2":
        depth = 2.0
    elif label == "entropy_gate":
        depth = 8.0
    elif label in ("entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"):
        sf = med("shrunk_frac") or 0.0
        depth = sf * 2.0 + (1 - sf) * 8.0

    mat_val = med("mat")
    utilization = (mat_val / depth) if (mat_val is not None and depth) else None

    return {
        "fail": sum(p["fail"] for p in passes),
        "throughput": med("throughput"),
        "mat": mat_val,
        "effective_depth": depth,
        "utilization": utilization,
        "e2e_p50": med("e2e_p50"),
        "h_mean_avg": med("h_mean_avg"),
        "n_steps_logged": sum(p["n_steps_logged"] for p in passes),
        "gate_steps": sum(p.get("gate_steps") or 0 for p in passes),
        "shrunk_frac": med("shrunk_frac"),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-mode", required=True, choices=["depth8", "depth2", "gate", "nospec"])
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    args = parser.parse_args()

    if args.server_mode == "gate":
        arms = GATE_ARMS
        is_gate = True
    elif args.server_mode in ("depth8", "depth2"):
        arms = [args.server_mode]
        is_gate = False
    else:
        arms = ["nospec"]
        is_gate = False

    if is_gate and not os.path.exists(STEP_LOG_SENTINEL):
        open(STEP_LOG_SENTINEL, "w").close()
        print(f"[setup] created {STEP_LOG_SENTINEL}", flush=True)

    prompt_path = os.path.join(ROOT, "prompts", f"prompts_{args.dataset}.json")
    with open(prompt_path) as f:
        all_prompts = json.load(f)

    import random as _random
    rng = _random.Random(101)
    pool = list(range(len(all_prompts)))
    rng.shuffle(pool)
    num_groups = min(NUM_GROUPS, len(all_prompts) // N)
    groups = [sorted(pool[i * N:(i + 1) * N]) for i in range(num_groups)]

    conn = aiohttp.TCPConnector(limit=64)
    all_results = {}
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for gi, idxs in enumerate(groups):
            prompts = [all_prompts[i] for i in idxs[:N_CONCURRENT]]
            print(f"\n=== [{args.dataset}/{args.server_mode}] group {gi} "
                  f"(prompt idxs {idxs[:4]}..., using first {N_CONCURRENT}) ===", flush=True)
            all_results[gi] = {}
            for label in arms:
                for attempt in range(3):
                    try:
                        r = await measure(s, label, prompts, is_gate)
                        break
                    except aiohttp.ClientConnectionError as e:
                        print(f"  {label:20s} connection error (attempt {attempt+1}/3): {e} -- retrying", flush=True)
                        await asyncio.sleep(5.0)
                else:
                    r = {"error": "server disconnected after 3 retries"}
                all_results[gi][label] = r
                if "error" in r:
                    print(f"  {label:20s} ERROR: {r['error']}", flush=True)
                else:
                    mat_str = f"{r['mat']:.3f}" if r['mat'] is not None else "n/a"
                    util_str = f"{r['utilization']:.3f}" if r['utilization'] is not None else "n/a"
                    st = f"  shrunk={r['shrunk_frac']*100:.0f}%" if r.get("shrunk_frac") is not None else ""
                    print(f"  {label:20s} tput={r['throughput']:7.2f} tok/s  "
                          f"e2e_p50={r['e2e_p50']*1000:7.1f}ms  MAT={mat_str}  util={util_str}  "
                          f"fail={r['fail']}{st}", flush=True)

            outdir = os.path.join(ROOT, "results", "final_experiments", "n1")
            os.makedirs(outdir, exist_ok=True)
            partial_path = os.path.join(outdir, f"{args.dataset}_{args.server_mode}.json")
            with open(partial_path, "w") as pf:
                json.dump({"groups": groups, "results": all_results}, pf, indent=2)

    print(f"\nsaved to {partial_path}", flush=True)


asyncio.run(main())
