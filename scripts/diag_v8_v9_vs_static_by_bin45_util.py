#!/usr/bin/env python3
"""45-bin version of diag_v8_v9_vs_static_by_bin.py (widened from 15 bins,
same pooling/sorting pattern, ~12-13 prompts/bin from a 576-prompt pool
instead of 192) with utilization = accept_len/depth_reached added as a
column alongside MAT/throughput/e2e_p50, computed from FEATURE_LOG rows
captured during the very same requests (no separate utilization pass
needed -- FEATURE_LOG=1 must be set at server boot).

Same 5 arms, same n=16/rate=0 (true burst) scope, same NPASS=5 median-over-
passes methodology as every prior run in this series.
"""
import asyncio, json, os, statistics, sys, time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
FEATURE_LOG_PATH = "/home/ubuntu/sglang_work/feature_log.jsonl"
TAU = "0:0.725,2:0.124,4:0.011"
NPASS = 5
N = 16
RATE = 0
MT = 256
V8_LOW_CUT = 1.428
V8_HIGH_CUT = 1.607
V8_BD_LOW = 9
V8_BD_MID = 8
V8_BD_HIGH = 7

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "entropy_bins_45.json")) as f:
    BINS = json.load(f)

ECHO_BDS = [7, 8, 9]
ARMS = [f"echo_full_bd{bd}" for bd in ECHO_BDS] + ["entropy_v8", "entropy_v9"]


def gate_mode_for(label):
    if label in ("entropy_v8", "entropy_v9"):
        return label
    return "echo_full"


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label in ("entropy_v8", "entropy_v9"):
        base["mode"] = label
        base["budget_depth"] = 8
        base["entropy_v8_low_cut"] = V8_LOW_CUT
        base["entropy_v8_high_cut"] = V8_HIGH_CUT
        base["entropy_v8_bd_low"] = V8_BD_LOW
        base["entropy_v8_bd_mid"] = V8_BD_MID
        base["entropy_v8_bd_high"] = V8_BD_HIGH
        if label == "entropy_v9":
            base["entropy_lambda"] = 0.2
            base["entropy_score_floor"] = -1.5
    else:
        bd = int(label.split("bd")[1])
        base["mode"] = "echo_full"
        base["budget_depth"] = bd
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


def read_rows_for_mode(mode, min_line=0):
    rows = []
    with open(FEATURE_LOG_PATH) as f:
        for i, line in enumerate(f):
            if i < min_line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("mode") == mode:
                rows.append(d)
    return rows


async def run_cell(s, prompts, mt, seed, gate_mode):
    import random
    rng = random.Random(seed)
    picks = [prompts[rng.randrange(len(prompts))] for _ in range(N)]

    with open(FEATURE_LOG_PATH) as f:
        start_line = sum(1 for _ in f)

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

    feat_rows = read_rows_for_mode(gate_mode, min_line=start_line)
    total_accept = sum(r["accept_len"] for r in feat_rows if "accept_len" in r)
    total_depth = sum(r["depth_reached"] for r in feat_rows if "depth_reached" in r)
    utilization = total_accept / total_depth if total_depth else None

    return {"fail": fail, "throughput": tot / wall,
            "mat": tot / ver if ver else None,
            "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
            "utilization": utilization, "n_feat_rows": len(feat_rows)}


async def measure(s, label, prompts, seed):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, prompts, min(24, MT), seed + 5000, gate_mode_for(label))  # discarded warmup
    await flush(s)
    return await run_cell(s, prompts, MT, seed, gate_mode_for(label))


def orders_for(items, p_idx):
    rot = p_idx % len(items)
    return items[rot:] + items[:rot]


async def main():
    conn = aiohttp.TCPConnector(limit=400, force_close=True, enable_cleanup_closed=True)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=1800)) as s:
        open(FEATURE_LOG_PATH, "w").close()
        set_arm("echo_full_bd8"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, BINS[len(BINS) // 2]["prompts"], 24, 999, "echo_full")  # global warm, discarded

        METRICS = ["mat", "throughput", "e2e_p50", "utilization"]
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
                        util_str = f"{r['utilization']:.4f}" if r['utilization'] is not None else "N/A"
                        print(f"[bin{bin_idx:2d} h={b['h_mean_mean']:.3f} pass{p_idx}] {label:16s} "
                              f"MAT={r['mat']:.4f} tput={r['throughput']:7.2f} "
                              f"e2e_p50={r['e2e_p50']*1000:7.1f}ms util={util_str} "
                              f"(nrows={r['n_feat_rows']}) fail={r['fail']}", flush=True)
                    else:
                        print(f"[bin{bin_idx:2d} pass{p_idx}] {label:16s} FAILED", flush=True)

            med = {}
            for label in ARMS:
                rs = [pass_results.get((label, p)) for p in range(NPASS)]
                rs = [r for r in rs if r]
                if len(rs) >= 2:
                    m = {}
                    for k in METRICS:
                        vals = [r[k] for r in rs if r.get(k) is not None]
                        m[k] = statistics.median(vals) if vals else None
                    med[label] = m
            all_med[bin_idx] = med

            best_mat_arm = max((a for a in med if med[a]["mat"] is not None),
                                key=lambda a: med[a]["mat"]) if med else None
            print(f"\n=== bin {bin_idx} (h_mean~{b['h_mean_mean']:.3f}) MEDIAN over {NPASS} passes, "
                  f"best MAT arm: {best_mat_arm} ===", flush=True)
            for label in ARMS:
                if label in med:
                    m = med[label]
                    util_str = f"{m['utilization']:.4f}" if m['utilization'] is not None else "N/A"
                    print(f"  {label:16s} MAT={m['mat']:.4f} tput={m['throughput']:7.2f} "
                          f"e2e_p50={m['e2e_p50']*1000:7.1f}ms util={util_str}", flush=True)
            print(flush=True)

        print("\n=== FULL SUMMARY (MAT): entropy_v9/v8 vs static echo_full(7,8,9) across 45 entropy bins (n=16, rate=0) ===", flush=True)
        header = f"{'bin':>3} {'h_mean':>7} " + " ".join(f"{a:>16s}" for a in ARMS)
        print(header, flush=True)
        for b in BINS:
            bin_idx = b["bin_idx"]
            m = all_med.get(bin_idx, {})
            row = f"{bin_idx:3d} {b['h_mean_mean']:7.3f} "
            row += " ".join(f"{m[a]['mat']:16.3f}" if a in m and m[a]['mat'] is not None else f"{'--':>16s}" for a in ARMS)
            print(row, flush=True)

        print("\n=== FULL SUMMARY (utilization): across 45 entropy bins (n=16, rate=0) ===", flush=True)
        print(header, flush=True)
        for b in BINS:
            bin_idx = b["bin_idx"]
            m = all_med.get(bin_idx, {})
            row = f"{bin_idx:3d} {b['h_mean_mean']:7.3f} "
            row += " ".join(f"{m[a]['utilization']:16.4f}" if a in m and m[a]['utilization'] is not None else f"{'--':>16s}" for a in ARMS)
            print(row, flush=True)

        out = {"bins": [{"bin_idx": b["bin_idx"], "h_mean_mean": b["h_mean_mean"],
                          "results": all_med.get(b["bin_idx"], {})} for b in BINS]}
        with open(os.path.join(ROOT, "results", "entropy_v8_v9_vs_static_by_bin45_util.json"), "w") as f:
            json.dump(out, f, indent=2)
        print("\nsaved to results/entropy_v8_v9_vs_static_by_bin45_util.json", flush=True)


asyncio.run(main())
