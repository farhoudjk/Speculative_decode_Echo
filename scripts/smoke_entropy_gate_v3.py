"""Smoke test + small throughput comparison for entropy_gate_v3.

Same protocol and the SAME prompt construction as smoke_entropy_gate_v2.py
(imported directly, not re-stated, so the two modes are measured on a
byte-identical mixed-difficulty batch): HumanEval code prompts interleaved
with open-ended prose prompts, so each decode step's batch is genuinely
heterogeneous and the per-row split actually splits something.

v3's correctness bar is HIGHER than v2's, because v3 merges two REAL
results instead of one real + one synthetic. A v2 bug could only ever
leave an excluded row unchanged; a v3 bug can assign the trivial-verify
half's tokens to the wrong requests, or write their KV at the wrong
seq_len. Both show up here:
  1. no exceptions / non-200s
  2. every response COHERENT (row-misassignment garbles text)
  3. temperature=0 determinism across repeated runs -- the sharpest
     available probe for KV/position corruption
  4. a non-degenerate throughput number vs entropy_gate and v2
"""
import asyncio
import json
import os
import sys
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
TAU = "0:0.725,2:0.124,4:0.011"
H_CUTOFF = 1.35
MT = 64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from smoke_entropy_gate_v2 import (  # noqa: E402
    build_prompts,
    coherence_report,
    run_batch,
)


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label in ("entropy_gate_v2", "entropy_gate_v3"):
        base["mode"] = label
        base["budget_depth"] = 8
        base["entropy_gate_h_cutoff"] = H_CUTOFF
        base["entropy_gate_bypass_enabled"] = True
        base["entropy_gate_v2_min_kept_rows"] = 1
    elif label == "entropy_gate":
        base["mode"] = "entropy_gate"
        base["budget_depth"] = 8
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
        base["entropy_gate_h_cutoff"] = H_CUTOFF
        base["entropy_gate_bypass_enabled"] = True
    else:
        base["mode"] = "echo_full"
        base["budget_depth"] = 8
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    arms = sys.argv[2].split(",") if len(sys.argv) > 2 else [
        "echo_full", "entropy_gate", "entropy_gate_v2", "entropy_gate_v3"
    ]
    prompts = build_prompts(n)
    conn = aiohttp.TCPConnector(limit=64)
    timeout = aiohttp.ClientTimeout(total=600)

    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        report = {}
        for arm in arms:
            set_arm(arm)
            await asyncio.sleep(1.5)
            print(f"\n===== arm={arm} n={n} mt={MT} =====", flush=True)

            runs = []
            for p in range(2):
                res, wall = await run_batch(s, prompts)
                probs = coherence_report(res)
                toks = sum(
                    o.get("meta_info", {}).get("completion_tokens", 0)
                    for o in res
                    if "error" not in o
                )
                print(
                    f"  pass{p}: wall={wall:.2f}s tok={toks} "
                    f"tput={toks/wall:.1f} tok/s problems={len(probs)}",
                    flush=True,
                )
                for pr in probs:
                    print(f"    PROBLEM row={pr[0]} {pr[1]} {pr[2][:120]!r}", flush=True)
                runs.append((res, wall, toks))

            a, b = runs[0][0], runs[1][0]
            mismatch = [
                i for i in range(len(a))
                if "error" not in a[i] and "error" not in b[i]
                and a[i].get("text") != b[i].get("text")
            ]
            print(
                f"  determinism: {len(a)-len(mismatch)}/{len(a)} identical at temp=0",
                flush=True,
            )
            for i in mismatch[:3]:
                print(
                    f"    DIFF row={i}\n      A={a[i].get('text','')[:150]!r}"
                    f"\n      B={b[i].get('text','')[:150]!r}",
                    flush=True,
                )
            for i in (0, 1):
                mi = a[i].get("meta_info", {}) if "error" not in a[i] else {}
                print(
                    f"  row{i} meta: spec_verify_ct={mi.get('spec_verify_ct')} "
                    f"accept_len={mi.get('spec_accept_length')} "
                    f"completion_tokens={mi.get('completion_tokens')}",
                    flush=True,
                )

            report[arm] = {
                "best_tput": max(r[2] / r[1] for r in runs),
                "problems": sum(len(coherence_report(r[0])) for r in runs),
                "determinism_mismatch": len(mismatch),
                "sample_text": (
                    a[0].get("text", "")[:200] if "error" not in a[0] else a[0]["error"]
                ),
            }

        print("\n===== SUMMARY =====")
        for k, v in report.items():
            print(
                f"{k:18s}: tput={v['best_tput']:7.1f} tok/s "
                f"problems={v['problems']} temp0_mismatch={v['determinism_mismatch']}"
            )
        if "entropy_gate" in report and "entropy_gate_v3" in report:
            g = report["entropy_gate"]["best_tput"]
            v3 = report["entropy_gate_v3"]["best_tput"]
            print(f"v3 vs entropy_gate: {100*(v3-g)/g:+.1f}%")
        if "entropy_gate_v2" in report and "entropy_gate_v3" in report:
            v2 = report["entropy_gate_v2"]["best_tput"]
            v3 = report["entropy_gate_v3"]["best_tput"]
            print(f"v3 vs v2          : {100*(v3-v2)/v2:+.1f}%")

        out = os.path.join(ROOT, "results", "smoke_entropy_gate_v3.json")
        with open(out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"wrote {out}")


asyncio.run(main())
