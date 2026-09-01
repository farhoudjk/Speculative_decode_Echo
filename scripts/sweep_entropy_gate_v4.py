"""entropy_gate_v4: correctness smoke + throughput/MAT sweep.

v4 replaces entropy_gate's above-cutoff destination -- a 1-node trivial
verify -- with a SMALL REAL TREE (a third speculative_num_steps /
speculative_num_draft_tokens shape, applied through the same
build_adaptive_runtime_state/apply_runtime_state machinery). The question
this script answers is exactly that A/B: is a shrunk real tree a better
"above cutoff" behavior than a 1-node bypass?

Same methodology and control-file JSON shape as
scripts/sweep_entropy_gate_v3_recal.py, and the SAME n=16 mixed-difficulty
prompt batch (build_prompts from smoke_entropy_gate_v2 -- alternating
HumanEval code prompts and open-ended prose prompts) the v2/v3
comparisons this session used, so the numbers are directly comparable to
the tables recorded in sglang_budget_gate.py's v2/v3 docstrings.

Arms:
  echo_full bd8                 -- static control (~317-328 tok/s expected)
  entropy_gate h=1.35           -- the incumbent (~375-387 tok/s expected)
  entropy_gate_v4 depth=2       -- shrunk real tree, 16 draft tokens
  entropy_gate_v4 depth=3       -- shrunk real tree, 24 draft tokens

Correctness gates, checked before any throughput number is believed:
  1. zero non-200s / exceptions
  2. zero coherence problems (a row-misassignment garbles output)
  3. temperature=0 determinism: the same prompt run twice must return a
     byte-identical response. This is the primary corruption signal used
     throughout this session -- a KV/position tracking bug from the shape
     switch would show up here first.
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

BASE = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_echo_full():
    _write({**BASE, "mode": "echo_full", "budget_depth": 8})


def set_entropy_gate(cutoff=1.35):
    _write({**BASE, "mode": "entropy_gate", "budget_depth": 8,
            "entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
            "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5,
            "entropy_gate_h_cutoff": cutoff,
            "entropy_gate_bypass_enabled": True})


def set_v4(depth, cutoff=-1.0):
    """cutoff=-1.0 is the inherit sentinel -- v4 then gates on the shared,
    calibrated entropy_gate_h_cutoff (1.35), which is the shipped design."""
    _write({**BASE, "mode": "entropy_gate_v4", "budget_depth": 8,
            "entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
            "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5,
            "entropy_gate_h_cutoff": 1.35,
            "entropy_gate_v4_h_cutoff": cutoff,
            "entropy_gate_v4_shrunk_depth": depth,
            "entropy_gate_bypass_enabled": True})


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
            return {"error": f"HTTP {r.status}: {(await r.text())[:300]}"}
        return await r.json()


async def measure(s, prompts, reps=3):
    """reps repeated passes; report the BEST tok/s plus all of them, the
    mean MAT, and the last pass's texts. `determinism` compares the FIRST
    pass's texts against the LAST pass's -- same arm, same prompts,
    temperature=0, so anything other than n/n identical is corruption."""
    tputs, mats, probs = [], [], 0
    first_texts, texts = None, None
    for _ in range(reps):
        await flush(s)
        t0 = time.monotonic()
        res = await asyncio.gather(*[one(s, p) for p in prompts])
        wall = time.monotonic() - t0
        errs = [o for o in res if "error" in o]
        if errs:
            return {"error": errs[0]["error"], "n_errors": len(errs)}
        toks = sum(o.get("meta_info", {}).get("completion_tokens", 0) for o in res)
        tputs.append(toks / wall)
        m = [o.get("meta_info", {}).get("spec_accept_length") for o in res]
        m = [x for x in m if x is not None]
        if m:
            mats.append(sum(m) / len(m))
        probs += len(coherence_report(res))
        texts = [o.get("text", "") for o in res]
        if first_texts is None:
            first_texts = texts
    det = sum(1 for a, b in zip(first_texts, texts) if a == b)
    return {
        "tput": max(tputs),
        "tput_all": tputs,
        "mat": (sum(mats) / len(mats)) if mats else None,
        "problems": probs,
        "determinism": f"{det}/{len(prompts)}",
        "texts": texts,
    }


def show(label, r, n, base_texts=None):
    if "error" in r:
        print(f"{label:<28}: ERROR {r['error']}", flush=True)
        return None
    t = r.pop("texts", None)
    ident = (sum(1 for a, b in zip(t, base_texts) if a == b)
             if base_texts else None)
    if ident is not None:
        r["identical_to_echo_full"] = f"{ident}/{n}"
    print(f"{label:<28}: {r['tput']:7.1f} tok/s  mat={r['mat']:.3f}  "
          f"problems={r['problems']}  det={r['determinism']}"
          + (f"  vs_echo={ident}/{n}" if ident is not None else ""), flush=True)
    return t


async def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    prompts = build_prompts(n)
    conn = aiohttp.TCPConnector(limit=64)
    out = {"config": {"n": n, "max_new_tokens": MT, "reps": reps}}
    async with aiohttp.ClientSession(
        connector=conn, timeout=aiohttp.ClientTimeout(total=3600)
    ) as s:
        set_echo_full()
        await asyncio.sleep(1.5)
        r = await measure(s, prompts, reps)
        base_texts = show("echo_full bd8", r, n)
        out["echo_full_bd8"] = r

        set_entropy_gate()
        await asyncio.sleep(1.5)
        r = await measure(s, prompts, reps)
        show("entropy_gate h=1.35", r, n, base_texts)
        out["entropy_gate_h1.35"] = r

        for depth in (2, 3):
            set_v4(depth)
            # First switch to a new shrunk depth builds a SpecRuntimeState
            # (attention backends + CUDA graph capture) -- seconds of work,
            # paid inside the first decode step that reaches it. Give it
            # room so the build does not land inside a timed pass.
            await asyncio.sleep(3.0)
            r = await measure(s, prompts, reps)
            show(f"entropy_gate_v4 depth={depth}", r, n, base_texts)
            out[f"v4_depth{depth}"] = r

    p = os.path.join(ROOT, "results", "entropy_gate_v4_sweep.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {p}")


if __name__ == "__main__":
    asyncio.run(main())
