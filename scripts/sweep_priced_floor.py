#!/usr/bin/env python3
"""Sweep priced's flat tau_floor to find the magnitude that widens its MAT
margin over echo_full most, at both a slack-heavy (n=32) and scarcity-heavy
(n=128) cell. MAT-only: the prior smoke test showed MAT is stable across
passes (<=1.4% spread) while throughput/ITL/E2E are not (up to 86% spread,
warmup/session drift) -- so this sweep skips streaming latency entirely and
just does repeated non-streaming MAT reads, two interleaved passes per point
for a cheap stability check.
"""
import asyncio, json, os
import aiohttp

CTRL = "/home/farhoud/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"

with open("/home/farhoud/sglang_work/prompts_gsm8k.json") as f:
    POOL = json.load(f)


def set_arm(mode, tau_floor=0.02):
    cfg = {"mode": mode, "budget_depth": 4, "tau": TAU,
           "mvss_quantile": 0.5, "tau_floor": tau_floor, "floor_scale": 0.05}
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        r.raise_for_status()
        j = await r.json()
        return j["meta_info"]


async def run_cell(s, n, mt=32):
    prompts = [POOL[i % len(POOL)] for i in range(n)]
    metas = await asyncio.gather(*[one(s, p, mt) for p in prompts])
    tot = sum(m["completion_tokens"] for m in metas)
    ver = sum(m["spec_verify_ct"] for m in metas)
    prop = sum(m["spec_num_proposed_drafts"] for m in metas)
    corr = sum(m["spec_num_correct_drafts"] for m in metas)
    return {"mat": tot / ver if ver else None, "accept_rate": corr / max(prop, 1),
            "proposed": prop}


async def measure(s, mode, n, tau_floor=0.02):
    set_arm(mode, tau_floor)
    await asyncio.sleep(0.3)
    await flush(s)
    await run_cell(s, max(8, n // 4), mt=24)  # discarded warmup
    await flush(s)
    return await run_cell(s, n, mt=32)


async def main():
    floors = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35]
    ns = [32, 128]

    conn = aiohttp.TCPConnector(limit=300)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=300)) as s:
        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await run_cell(s, 32, mt=24)  # global warm

        base = {}
        for n in ns:
            r0 = await measure(s, "echo_full", n)
            r1 = await measure(s, "echo_full", n)
            base[n] = {"mat": (r0["mat"] + r1["mat"]) / 2,
                       "spread": 100 * abs(r0["mat"] - r1["mat"]) / r0["mat"]}
            print(f"echo_full n={n:4d} MAT pass0={r0['mat']:.4f} pass1={r1['mat']:.4f} "
                  f"avg={base[n]['mat']:.4f} (spread {base[n]['spread']:.2f}%)")

        print()
        results = {}
        for n in ns:
            for fl in floors:
                r0 = await measure(s, "priced", n, tau_floor=fl)
                r1 = await measure(s, "priced", n, tau_floor=fl)
                avg = (r0["mat"] + r1["mat"]) / 2
                spread = 100 * abs(r0["mat"] - r1["mat"]) / avg
                edge = 100 * (avg - base[n]["mat"]) / base[n]["mat"]
                results[(n, fl)] = {"mat": avg, "spread": spread, "edge": edge,
                                     "accept0": r0["accept_rate"], "proposed0": r0["proposed"]}
                print(f"priced n={n:4d} floor={fl:.2f} MAT pass0={r0['mat']:.4f} pass1={r1['mat']:.4f} "
                      f"avg={avg:.4f} (spread {spread:.2f}%)  edge_vs_echo_full={edge:+.2f}%  "
                      f"accept%={100*r0['accept_rate']:.2f}  proposed={r0['proposed']}")

        print("\n=== summary: priced edge over echo_full by floor, per n ===")
        for n in ns:
            print(f"n={n}:")
            for fl in floors:
                r = results[(n, fl)]
                flag = " <-- unstable" if r["spread"] > 2.0 else ""
                print(f"    floor={fl:.2f}  edge={r['edge']:+6.2f}%  (spread {r['spread']:.2f}%){flag}")
            best = max(floors, key=lambda f: results[(n, f)]["edge"])
            print(f"    BEST floor for n={n}: {best} (edge {results[(n, best)]['edge']:+.2f}%)")


asyncio.run(main())
