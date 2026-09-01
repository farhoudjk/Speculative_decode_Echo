#!/usr/bin/env python3
"""Per-decode-step trace: entropy_gate Strategy A, entropy_gate Strategy
B (h_cutoff=1.55), and static echo_full at budget_depth=9, on random
HumanEval group 4 (prompt indices
[3, 77, 86, 97, 120, 152, 176, 181, 214, 217, 225, 231, 239], no entropy
stratification), at N=8 concurrent requests.

Unlike every prior sweep in this series (aggregate throughput only), this
captures the FULL per-step record via STEP_TIME_LOG's sentinel-file
mechanism (touch /home/ubuntu/sglang_work/step_time_log.enable --
env-var-based STEP_TIME_LOG=1 does not reliably reach the sglang
scheduler subprocess, see eagle_worker_v2.patched.py's
_step_time_log_enabled docstring for why): per-step spec_steps,
batch_size, h_mean (draft-model entropy driving that step's decision),
elapsed_s (total), draft_elapsed_s and verify_elapsed_s (the drafter/
verifier wall-clock split this diagnostic is specifically for).

Requires the sentinel file to exist BEFORE this script runs (not created
here, since enabling/disabling logging is a deliberate before/after step
around whichever arm is being measured) and the log file path to be
known so this script can isolate just the lines written during its own
run (by line-count before/after, same technique as the other per-request
diagnostics in this session).

Single pass (not NPASS-median) since this is about the full step-level
record, not a clean aggregate.
"""
import asyncio, json, os, statistics, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
STEP_LOG_PATH = "/home/ubuntu/sglang_work/step_time_log.jsonl"
TAU = "0:0.725,2:0.124,4:0.011"
N = 8
MT = 256
GROUP_IDX = 4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "random_humaneval_bins_5.json")) as f:
    GROUPS = json.load(f)["bins"]
GROUP = next(g for g in GROUPS if g["bin_idx"] == GROUP_IDX)

ARMS = ["entropy_gate_stratA", "entropy_gate_stratB_hc155", "echo_full_bd9"]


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
    return [json.loads(l) for l in lines if l.strip()]


async def measure_with_trace(s, label, prompts, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, prompts, min(24, MT), seed + 5000)  # discarded warmup
    await flush(s)
    start_line = line_count()
    result = await run_cell(s, prompts, MT, seed)
    steps = read_lines_from(start_line)
    return result, steps


def summarize_steps(steps):
    n = len(steps)
    if n == 0:
        return {"n_steps": 0}
    h_vals = [s["h_mean"] for s in steps if s.get("h_mean") is not None]
    draft_vals = [s["draft_elapsed_s"] for s in steps if s.get("draft_elapsed_s") is not None]
    verify_vals = [s["verify_elapsed_s"] for s in steps if s.get("verify_elapsed_s") is not None]
    total_vals = [s["elapsed_s"] for s in steps if s.get("elapsed_s") is not None]
    accept_vals = [s["mean_accept_len"] for s in steps if s.get("mean_accept_len") is not None]
    return {
        "n_steps": n,
        "n_steps_with_draft": len(draft_vals),
        "n_steps_bypassed": n - len(draft_vals),
        "h_mean_avg": statistics.mean(h_vals) if h_vals else None,
        "h_mean_min": min(h_vals) if h_vals else None,
        "h_mean_max": max(h_vals) if h_vals else None,
        "draft_elapsed_avg_ms": statistics.mean(draft_vals) * 1000 if draft_vals else None,
        "draft_elapsed_total_s": sum(draft_vals) if draft_vals else 0.0,
        "verify_elapsed_avg_ms": statistics.mean(verify_vals) * 1000 if verify_vals else None,
        "verify_elapsed_total_s": sum(verify_vals) if verify_vals else 0.0,
        "total_elapsed_avg_ms": statistics.mean(total_vals) * 1000 if total_vals else None,
        "total_elapsed_total_s": sum(total_vals) if total_vals else 0.0,
        "mean_accept_len_avg": statistics.mean(accept_vals) if accept_vals else None,
    }


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        prompts = GROUP["prompts"]
        print(f"=== group {GROUP_IDX} (random HumanEval, {len(prompts)} prompts), N={N} ===\n", flush=True)

        all_data = {}
        for label in ARMS:
            result, steps = await measure_with_trace(s, label, prompts, seed=12345)
            summ = summarize_steps(steps)
            all_data[label] = {"result": result, "summary": summ, "steps": steps}

            print(f"--- {label} ---", flush=True)
            print(f"  throughput={result['throughput']:.2f} tok/s  MAT={result['mat']:.4f}  "
                  f"e2e_p50={result['e2e_p50']*1000:.1f}ms  fail={result['fail']}", flush=True)
            print(f"  decode steps this run: {summ['n_steps']} "
                  f"(drafted: {summ['n_steps_with_draft']}, bypassed: {summ['n_steps_bypassed']})", flush=True)
            if summ['h_mean_avg'] is not None:
                print(f"  h_mean: avg={summ['h_mean_avg']:.4f} min={summ['h_mean_min']:.4f} max={summ['h_mean_max']:.4f}", flush=True)
            print(f"  mean_accept_len avg: {summ['mean_accept_len_avg']:.4f}" if summ['mean_accept_len_avg'] is not None else "  mean_accept_len avg: n/a", flush=True)
            print(f"  draft_elapsed:  avg={summ['draft_elapsed_avg_ms']:.3f}ms/step  total={summ['draft_elapsed_total_s']:.3f}s"
                  if summ['draft_elapsed_avg_ms'] is not None else "  draft_elapsed:  n/a (no drafted steps)", flush=True)
            print(f"  verify_elapsed: avg={summ['verify_elapsed_avg_ms']:.3f}ms/step  total={summ['verify_elapsed_total_s']:.3f}s", flush=True)
            print(f"  total_elapsed:  avg={summ['total_elapsed_avg_ms']:.3f}ms/step  total={summ['total_elapsed_total_s']:.3f}s", flush=True)
            draft_share = (summ['draft_elapsed_total_s'] / summ['total_elapsed_total_s'] * 100) if summ['total_elapsed_total_s'] else 0
            verify_share = (summ['verify_elapsed_total_s'] / summ['total_elapsed_total_s'] * 100) if summ['total_elapsed_total_s'] else 0
            print(f"  drafter share of total wall time: {draft_share:.1f}%   verifier share: {verify_share:.1f}%\n", flush=True)

        out_path = os.path.join(ROOT, "results", "group4_n8_a_b155_bd9_steptrace.json")
        with open(out_path, "w") as f:
            json.dump(all_data, f, indent=2)
        print(f"saved full per-step trace to {out_path}", flush=True)


asyncio.run(main())
