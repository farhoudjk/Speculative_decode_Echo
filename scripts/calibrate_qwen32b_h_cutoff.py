"""entropy_gate_h_cutoff sweep for Qwen3-32B on this H100 pod.
Adapted from calibrate_llama_h_cutoff.py (same template). Uses this
session's freshly calibrated entropy_v6_h_ref=1.5870 (median h_mean,
n=12669 uniform-mode rows, results/feature_log.jsonl via
scripts/calibrate_h_ref.py) and tau=0:0.659,2:0.131,4:0.036
(Youden's-J-optimal per depth, n=29214/depth, via
scripts/collect_tau_calib_data.py) -- NOT the prior session's h_ref=1.7446
(different machine, per docs/ENTROPY_CALIBRATION_METHOD.md's own warning
that this constant is throughput-profile dependent, not just model
dependent). Cutoffs swept around the new h_ref.
"""
import asyncio, json, os, statistics
import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
URL = "http://127.0.0.1:30000/generate"
MT = 256  # mixed-length, cheaper than MT=1024 for a calibration sweep
NUM_GROUPS = 5
N = 16
N_CONCURRENT = 8  # a real batch, not N=1, so the gate mechanism is meaningfully exercised

ROOT = "/home/ubuntu/projects/Speculative_decode_Echo"
DATASETS = ["prompts_humaneval.json", "prompts_gsm8k.json", "prompts_alpaca.json"]
ALL_PROMPTS = []
for fname in DATASETS:
    with open(os.path.join(ROOT, "prompts", fname)) as f:
        ALL_PROMPTS.extend(json.load(f))

import random as _random
_rng = _random.Random(101)
_pool = list(range(len(ALL_PROMPTS)))
_rng.shuffle(_pool)
GROUPS = [sorted(_pool[i * N:(i + 1) * N]) for i in range(NUM_GROUPS)]

H_REF = 1.5870
TAU = "0:0.659,2:0.131,4:0.036"
CUTOFFS = [1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9]


def _write(cfg):
    with open(CTRL + ".tmp", "w") as f:
        json.dump(cfg, f)
    os.replace(CTRL + ".tmp", CTRL)


def set_cutoff(cutoff):
    _write({"tau": TAU, "mvss_quantile": 0.5, "tau_floor": 0.02,
            "floor_scale": 0.05, "min_active": 0, "budget_depth": 8,
            "mode": "entropy_gate", "entropy_gate_h_cutoff": cutoff,
            "entropy_gate_bypass_enabled": True,
            "entropy_v6_h_ref": H_REF, "entropy_v6_sensitivity": 0.5,
            "entropy_v6_depth_min_scale": 0.6, "entropy_v6_depth_max_scale": 1.5})


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(0.5)


async def one(s, p, mt):
    t0 = asyncio.get_event_loop().time()
    async with s.post(URL, json={"text": p, "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    wall = asyncio.get_event_loop().time() - t0
    meta = obj.get("meta_info", {})
    return meta.get("completion_tokens", 0), meta.get("spec_verify_ct", 0)


async def measure(s, cutoff, prompts):
    set_cutoff(cutoff)
    await asyncio.sleep(0.3)
    await flush(s)
    t0 = asyncio.get_event_loop().time()
    results = await asyncio.gather(*[one(s, p, MT) for p in prompts])
    wall = asyncio.get_event_loop().time() - t0
    tot = sum(r[0] for r in results)
    ver = sum(r[1] for r in results)
    return {"tput": tot / wall, "mat": tot / ver if ver else None}


async def main():
    out = {}
    for cutoff in CUTOFFS:
        mats, tputs = [], []
        conn = aiohttp.TCPConnector(limit=16, force_close=True)
        async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=300)) as s:
            for gi, idxs in enumerate(GROUPS):
                prompts = [ALL_PROMPTS[i] for i in idxs[:N_CONCURRENT]]
                r = await measure(s, cutoff, prompts)
                mats.append(r["mat"])
                tputs.append(r["tput"])
                print(f"  cutoff={cutoff}  group{gi} MAT={r['mat']:.4f} tput={r['tput']:.2f}", flush=True)
        out[cutoff] = {"mean_mat": statistics.mean(mats), "mean_tput": statistics.mean(tputs)}
        print(f"cutoff={cutoff}  MEAN MAT={statistics.mean(mats):.4f}  MEAN tput={statistics.mean(tputs):.2f}", flush=True)

    print("\n=== SUMMARY ===")
    best = max(out.items(), key=lambda kv: kv[1]["mean_tput"])
    for cutoff, r in sorted(out.items()):
        marker = " <== BEST" if cutoff == best[0] else ""
        print(f"  cutoff={cutoff}  tput={r['mean_tput']:.2f}  MAT={r['mean_mat']:.4f}{marker}")

    with open(os.path.join(ROOT, "results", "qwen32b_h_cutoff_calibration.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved to results/qwen32b_h_cutoff_calibration.json")
    print(f"BEST cutoff: {best[0]} (tput={best[1]['mean_tput']:.2f})")


asyncio.run(main())
