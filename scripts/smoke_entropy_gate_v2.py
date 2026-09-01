"""Smoke test + small throughput comparison for entropy_gate_v2.

Mixed-difficulty concurrent batch (HumanEval code prompts, which produce
low-entropy boilerplate continuations, interleaved with open-ended prose
prompts, which produce high-entropy ones) so that within one decode step
some rows sit below entropy_gate_h_cutoff and some above -- exactly the
heterogeneous case entropy_gate_v2's per-row exclusion exists for and
that entropy_gate's batch-mean verdict cannot represent.

Checks, in order of importance:
  1. no exceptions / non-200s
  2. every response is COHERENT (a silent row-misassignment in the
     re-expansion would garble at least one response)
  3. temperature=0 determinism across repeated runs (a KV/position
     tracking corruption classically shows up as non-determinism at
     temp=0, so this is the sharpest available corruption probe)
  4. a plausible (non-degenerate) throughput number vs entropy_gate
"""
import asyncio
import json
import os
import sys
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
H_CUTOFF = 1.35
MT = 64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUMANEVAL = json.load(open(os.path.join(ROOT, "prompts", "prompts_humaneval.json")))

OPEN_ENDED = [
    "Write a short story about a lighthouse keeper who discovers something unusual.",
    "Describe your thoughts on what makes a city feel alive.",
    "Imagine a conversation between two travelers who have never met.",
    "Explain, in your own words, why people enjoy looking at the ocean.",
    "Invent a new holiday and describe how people celebrate it.",
    "What would a museum built in the year 3000 display?",
    "Tell me about an ordinary afternoon that turned out to matter.",
    "Describe a place that exists only in someone's memory.",
]


def build_prompts(n):
    """Alternate easy (code) and hard (open-ended) so each decode step's
    batch is genuinely mixed-entropy."""
    out = []
    for i in range(n):
        if i % 2 == 0:
            out.append(HUMANEVAL[i % len(HUMANEVAL)])
        else:
            out.append(OPEN_ENDED[i % len(OPEN_ENDED)])
    return out


def set_arm(label):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "entropy_gate_v2":
        base["mode"] = "entropy_gate_v2"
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


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    async with s.post(
        URL,
        json={"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": mt}},
    ) as r:
        if r.status != 200:
            return {"error": f"HTTP {r.status}: {(await r.text())[:300]}"}
        return await r.json()


async def run_batch(s, prompts, mt=MT):
    await flush(s)
    t0 = time.monotonic()
    res = await asyncio.gather(*[one(s, p, mt) for p in prompts])
    wall = time.monotonic() - t0
    return res, wall


def coherence_report(res):
    """Flag obviously-corrupt output. A token-misassignment bug produces
    either empty text, or text with a very low ratio of printable ASCII /
    an absurd amount of replacement or control characters."""
    problems = []
    for i, o in enumerate(res):
        if "error" in o:
            problems.append((i, "ERROR", o["error"]))
            continue
        txt = o.get("text", "")
        if not txt.strip():
            problems.append((i, "EMPTY", ""))
            continue
        printable = sum(1 for c in txt if c.isprintable() or c in "\n\t")
        ratio = printable / max(1, len(txt))
        if ratio < 0.90:
            problems.append((i, f"NONPRINTABLE ratio={ratio:.2f}", txt[:120]))
    return problems


async def main():
    conn = aiohttp.TCPConnector(limit=64)
    timeout = aiohttp.ClientTimeout(total=600)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    prompts = build_prompts(n)

    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        report = {}
        for arm in ("entropy_gate", "entropy_gate_v2"):
            set_arm(arm)
            await asyncio.sleep(1.5)
            print(f"\n===== arm={arm} n={n} mt={MT} =====", flush=True)

            runs = []
            for p in range(2):  # 2 passes: determinism + throughput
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
                    print(f"    PROBLEM row={pr[0]} {pr[1]} {pr[2][:100]!r}", flush=True)
                runs.append((res, wall, toks))

            # temp=0 determinism between the two passes
            a, b = runs[0][0], runs[1][0]
            mismatch = [
                i
                for i in range(len(a))
                if "error" not in a[i]
                and "error" not in b[i]
                and a[i].get("text") != b[i].get("text")
            ]
            print(f"  determinism: {len(a)-len(mismatch)}/{len(a)} identical at temp=0", flush=True)
            for i in mismatch[:3]:
                print(f"    DIFF row={i}\n      A={a[i].get('text','')[:150]!r}\n      B={b[i].get('text','')[:150]!r}", flush=True)

            # spec meta for a couple of rows
            for i in (0, 1):
                mi = a[i].get("meta_info", {}) if "error" not in a[i] else {}
                print(
                    f"  row{i} meta: spec_verify_ct={mi.get('spec_verify_ct')} "
                    f"accept_len={mi.get('spec_accept_length')} "
                    f"completion_tokens={mi.get('completion_tokens')}",
                    flush=True,
                )

            best = max(r[2] / r[1] for r in runs)
            report[arm] = {
                "best_tput": best,
                "problems": sum(len(coherence_report(r[0])) for r in runs),
                "determinism_mismatch": len(mismatch),
                "sample_text": a[0].get("text", "")[:200] if "error" not in a[0] else a[0]["error"],
            }

        print("\n===== SUMMARY =====")
        for k, v in report.items():
            print(f"{k}: tput={v['best_tput']:.1f} tok/s problems={v['problems']} "
                  f"temp0_mismatch={v['determinism_mismatch']}")
        if "entropy_gate" in report and "entropy_gate_v2" in report:
            a = report["entropy_gate"]["best_tput"]
            b = report["entropy_gate_v2"]["best_tput"]
            print(f"v2 vs gate: {100*(b-a)/a:+.1f}%")
        out = os.path.join(ROOT, "results", "smoke_entropy_gate_v2.json")
        with open(out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"wrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
