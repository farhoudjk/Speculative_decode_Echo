"""entropy_gate_v3 sweep at the RECALIBRATED per-row cutoffs.

The prior sweep (scripts/sweep_entropy_gate_v3_cutoff.py) walked
1.35..2.10 against the SHARED entropy_gate_h_cutoff, which is a batch-MEAN
calibration. results/per_row_entropy_histogram.json now measures the real
per-ROW distribution (6033 readings, 473 steps) and shows why that sweep
mostly probed a degenerate regime:

    per-row p50 = 1.739, p70 = 1.903, p80 = 1.958, p85 = 1.986,
    p90 = 2.001, max = 2.073 (the ln(topk=8) = 2.079 ceiling)

At h=1.35 v3 demotes 73% of rows (hence MAT ~1.15); at h=2.10 it demotes
0% (hence "throughput jumps" -- it is plain echo_full). The entire useful
band is 1.90..2.00, which the prior sweep stepped straight over.

Cutoffs here are chosen from the MEASURED percentiles, not round numbers:
    1.903 = p70  -> 30% demoted
    1.958 = p80  -> 20% demoted
    1.986 = p85  -> 15% demoted
plus 1.35 (continuity with the prior sweep) and 2.10 (degenerate control,
should reproduce echo_full).

v3 now reads its OWN entropy_gate_v3_h_cutoff field, so this sweep cannot
perturb entropy_gate / entropy_gate_v2, both of which stay calibrated at
the shared 1.35.
"""
import asyncio
import json
import os
import sys
import time

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from smoke_entropy_gate_v2 import build_prompts, coherence_report  # noqa: E402

URL = "http://127.0.0.1:30000/generate"

# (cutoff, expected per-row demotion rate from the measured histogram)
V3_CUTOFFS = [
    (1.35, 0.729),
    (1.903, 0.301),
    (1.958, 0.200),
    (1.986, 0.148),
    (2.10, 0.000),
]


def set_v3(cutoff, min_kept=1):
    base = {
        "tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05,
        "mode": "entropy_gate_v3", "budget_depth": 8,
        "entropy_gate_h_cutoff": 1.35,
        "entropy_gate_v3_h_cutoff": cutoff,
        "entropy_gate_bypass_enabled": True,
        "entropy_gate_v2_min_kept_rows": min_kept,
    }
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_mode(mode, bypass=False):
    base = {
        "tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05,
        "mode": mode, "budget_depth": 8,
    }
    if bypass:
        base["entropy_gate_h_cutoff"] = 1.35
        base["entropy_gate_bypass_enabled"] = True
        base["entropy_v6_h_ref"] = 1.372
        base["entropy_v6_sensitivity"] = 0.5
        base["entropy_v6_depth_min_scale"] = 0.6
        base["entropy_v6_depth_max_scale"] = 1.5
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt):
    async with s.post(URL, json={
        "text": prompt,
        "sampling_params": {"temperature": 0, "max_new_tokens": MT},
    }) as r:
        if r.status != 200:
            return {"error": f"HTTP {r.status}"}
        return await r.json()


async def measure(s, prompts, reps=3):
    """reps repeated passes; report the BEST tok/s plus all of them, and the
    final pass's response texts so the caller can do a temperature=0
    determinism check across arms."""
    tputs, mats, probs, texts = [], [], 0, None
    for _ in range(reps):
        await flush(s)
        t0 = time.monotonic()
        res = await asyncio.gather(*[one(s, p) for p in prompts])
        wall = time.monotonic() - t0
        errs = [o for o in res if "error" in o]
        if errs:
            return {"error": errs[0]["error"]}
        toks = sum(o.get("meta_info", {}).get("completion_tokens", 0) for o in res)
        tputs.append(toks / wall)
        m = [o.get("meta_info", {}).get("spec_accept_length") for o in res]
        m = [x for x in m if x is not None]
        if m:
            mats.append(sum(m) / len(m))
        probs += len(coherence_report(res))
        texts = [o.get("text", "") for o in res]
    return {
        "tput": max(tputs),
        "tput_all": tputs,
        "mat": (sum(mats) / len(mats)) if mats else None,
        "problems": probs,
        "texts": texts,
    }


async def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    prompts = build_prompts(n)
    conn = aiohttp.TCPConnector(limit=64)
    out = {"config": {"n": n, "max_new_tokens": MT, "reps": 3}}
    async with aiohttp.ClientSession(
        connector=conn, timeout=aiohttp.ClientTimeout(total=1800)
    ) as s:
        set_mode("echo_full")
        await asyncio.sleep(1.5)
        r = await measure(s, prompts)
        base_texts = r.pop("texts", None)
        out["echo_full_bd8"] = r
        print(f"echo_full_bd8        : {r['tput']:7.1f} tok/s mat={r['mat']:.3f} "
              f"problems={r['problems']}", flush=True)

        set_mode("entropy_gate", bypass=True)
        await asyncio.sleep(1.5)
        r = await measure(s, prompts)
        r.pop("texts", None)
        out["entropy_gate_h1.35"] = r
        print(f"entropy_gate h=1.35  : {r['tput']:7.1f} tok/s mat={r['mat']:.3f} "
              f"problems={r['problems']}", flush=True)

        for cutoff, exp_dem in V3_CUTOFFS:
            set_v3(cutoff)
            await asyncio.sleep(1.5)
            r = await measure(s, prompts)
            t = r.pop("texts", None)
            if "error" in r:
                print(f"v3 h={cutoff}: ERROR {r['error']}", flush=True)
                out[f"v3_h{cutoff}"] = r
                continue
            ident = (sum(1 for a, b in zip(t, base_texts) if a == b)
                     if base_texts else None)
            r["identical_to_echo_full"] = ident
            r["expected_demotion_rate"] = exp_dem
            out[f"v3_h{cutoff}"] = r
            print(f"v3 h={cutoff:<6} (dem {exp_dem*100:4.1f}%): {r['tput']:7.1f} tok/s "
                  f"mat={r['mat']:.3f} problems={r['problems']} "
                  f"identical={ident}/{n}", flush=True)

    p = os.path.join(ROOT, "results", "entropy_gate_v3_recal_sweep.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {p}")


if __name__ == "__main__":
    asyncio.run(main())
