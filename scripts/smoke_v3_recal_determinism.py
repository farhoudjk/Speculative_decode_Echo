"""Correctness bar for the recalibrated v3 cutoff: temperature=0 determinism
WITHIN a mode (the same prompt run twice must be byte-identical), plus
coherence, plus zero failures. Run at the new default 1.958 and at the
p70/p85 neighbours.

NOTE the sweep's `identical_to_echo_full` column is a different and much
weaker check -- two different SPEC MODES need not emit identical text,
because a spec mode's output depends on tree shape only through which
tokens get verified, and any residual float non-associativity in a
differently-shaped batch can legally flip a near-tie argmax. The sharp
corruption probe is same-mode repeatability, which is what this does.
"""
import asyncio, json, os, sys, time
import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
TAU = "0:0.725,2:0.124,4:0.011"
MT = 64
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from smoke_entropy_gate_v2 import build_prompts, coherence_report
URL = "http://127.0.0.1:30000/generate"


def set_v3(cutoff):
    base = {"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05,
            "mode": "entropy_gate_v3", "budget_depth": 8,
            "entropy_gate_h_cutoff": 1.35, "entropy_gate_v3_h_cutoff": cutoff,
            "entropy_gate_bypass_enabled": True, "entropy_gate_v2_min_kept_rows": 1}
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


async def one(s, p):
    async with s.post(URL, json={"text": p, "sampling_params": {"temperature": 0, "max_new_tokens": MT}}) as r:
        if r.status != 200:
            return {"error": f"HTTP {r.status}"}
        return await r.json()


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def run(s, prompts):
    await flush(s)
    res = await asyncio.gather(*[one(s, p) for p in prompts])
    return res


async def main():
    n = 16
    prompts = build_prompts(n)
    out = {}
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=64),
                                     timeout=aiohttp.ClientTimeout(total=900)) as s:
        for cutoff in (1.903, 1.958, 1.986):
            set_v3(cutoff)
            await asyncio.sleep(1.5)
            a = await run(s, prompts)
            b = await run(s, prompts)
            errs = sum(1 for o in a + b if "error" in o)
            ta = [o.get("text", "") for o in a]
            tb = [o.get("text", "") for o in b]
            ident = sum(1 for x, y in zip(ta, tb) if x == y)
            prob = len(coherence_report(a)) + len(coherence_report(b))
            out[str(cutoff)] = {"errors": errs, "identical_same_mode": f"{ident}/{n}",
                                "coherence_problems": prob}
            print(f"v3 h={cutoff}: errors={errs} same-mode identical={ident}/{n} "
                  f"coherence_problems={prob}", flush=True)
            if ident < n:
                for i, (x, y) in enumerate(zip(ta, tb)):
                    if x != y:
                        print(f"   MISMATCH row {i}:\n    A={x[:200]!r}\n    B={y[:200]!r}", flush=True)
                        break
    p = os.path.join(ROOT, "results", "smoke_v3_recal_determinism.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", p)

asyncio.run(main())
