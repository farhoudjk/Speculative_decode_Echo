"""entropy_gate_v5: correctness smoke + throughput/MAT sweep + state-switch count.

v5 keeps entropy_gate_v4's degraded state EXACTLY (the same shrunk real
tree, same entropy_gate_v4_shrunk_depth, same cached SpecRuntimeState) and
changes only the EXIT rule: v4 re-asks "is this step's entropy above the
cutoff" every step and promotes back to the full tree the instant one
reading comes in low; v5 latches into the degraded state and only leaves it
once a FULL rolling window of realized per-step saturation fractions (rows
whose accept_len hit the shrunk tree's own ceiling) averages at or above
entropy_gate_v5_exit_saturation.

Same methodology, harness and prompt batch as scripts/sweep_entropy_gate_v4.py
so every number here is directly comparable to the tables in
sglang_budget_gate.py's v4 docstring.

Arms:
  echo_full bd8            -- static control (~325 tok/s measured)
  entropy_gate h=1.35      -- the original gate (~385 tok/s measured)
  entropy_gate_v4 depth=2  -- current best (~506-508 tok/s measured)
  entropy_gate_v5 depth=2  -- v4's shape, hysteretic exit

Correctness gates, checked before any throughput number is believed:
  1. zero non-200s / exceptions
  2. zero coherence problems
  3. temperature=0 determinism: same prompt run twice -> byte-identical.
     For v5 this carries EXTRA weight: v5 adds per-worker (not per-request)
     rolling-window state, so if that state could steer token SELECTION
     rather than only tree SHAPE, a fixed prompt's output would start
     depending on which unrelated requests happened to share its batch.
     The determinism check under concurrency is exactly the test for that.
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
V6 = {"entropy_v6_h_ref": 1.372, "entropy_v6_sensitivity": 0.5,
      "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5}


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_echo_full():
    _write({**BASE, "mode": "echo_full", "budget_depth": 8})


def set_entropy_gate(cutoff=1.35):
    _write({**BASE, **V6, "mode": "entropy_gate", "budget_depth": 8,
            "entropy_gate_h_cutoff": cutoff,
            "entropy_gate_bypass_enabled": True})


def set_v4(depth=2):
    _write({**BASE, **V6, "mode": "entropy_gate_v4", "budget_depth": 8,
            "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
            "entropy_gate_v4_shrunk_depth": depth,
            "entropy_gate_bypass_enabled": True})


def set_v5(depth=2, window=8, sat=0.75):
    _write({**BASE, **V6, "mode": "entropy_gate_v5", "budget_depth": 8,
            "entropy_gate_h_cutoff": 1.35, "entropy_gate_v4_h_cutoff": -1.0,
            "entropy_gate_v4_shrunk_depth": depth,
            "entropy_gate_v5_exit_window": window,
            "entropy_gate_v5_exit_saturation": sat,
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
    return {"tput": max(tputs), "tput_all": tputs,
            "mat": (sum(mats) / len(mats)) if mats else None,
            "problems": probs, "determinism": f"{det}/{len(prompts)}",
            "texts": texts}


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

        set_v4(2)
        await asyncio.sleep(3.0)
        r = await measure(s, prompts, reps)
        show("entropy_gate_v4 depth=2", r, n, base_texts)
        out["v4_depth2"] = r

        set_v5(2)
        await asyncio.sleep(3.0)
        r = await measure(s, prompts, reps)
        show("entropy_gate_v5 depth=2", r, n, base_texts)
        out["v5_depth2"] = r

    p = os.path.join(ROOT, "results", "entropy_gate_v5_sweep.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {p}")


if __name__ == "__main__":
    asyncio.run(main())
