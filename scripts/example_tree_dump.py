#!/usr/bin/env python3
"""Capture real draft trees (first decode step) for 16 requests x 3 arms.

Fires a batch of 16 prompts under each of echo_full / entropy_v2 / entropy_v3,
with TREE_DUMP=1 on the server, then reads back the FIRST decode step's tree
dump per request (token ids, parents, cumulative scores at every depth) plus
the request's actual generated text from the HTTP response and accept_lens
from the tree dump's own accept_lens field (real, from verify -- not
inferred). Writes one JSON file per arm with all 16 trees, for
render_tree_dump.py to turn into readable ASCII/text trees.

Requires: server launched with the current eagle_worker_v2.patched.py
installed and TREE_DUMP=1 TREE_DUMP_PATH=/home/ubuntu/sglang_work/tree_dump.jsonl
in its environment (see mvss_ext/README.md's TREE_DUMP section once added).
"""
import asyncio, json, os, sys

import aiohttp

CTRL = "/home/ubuntu/sglang_work/budget_control.json"
TREE_DUMP_PATH = os.environ.get("TREE_DUMP_PATH", "/home/ubuntu/sglang_work/tree_dump.jsonl")
URL = "http://127.0.0.1:30000/generate"
TAU = "0:0.725,2:0.124,4:0.011"
ARMS = ["echo_full", "entropy_v2", "entropy_v3"]
N = 16
MT = 32  # short: we only care about the FIRST decode step's tree per request

DATASET = os.environ.get("TREE_DUMP_DATASET", "alpaca")  # alpaca (chat/instruction) vs humaneval (code)
OUT_SUFFIX = os.environ.get("TREE_DUMP_OUT_SUFFIX", f"_{DATASET}")
PROMPTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts", f"prompts_{DATASET}.json",
)
with open(PROMPTS_PATH) as f:
    POOL = json.load(f)


def set_arm(label):
    base = {"budget_depth": 4, "tau": TAU, "mvss_quantile": 0.5,
            "tau_floor": 0.02, "floor_scale": 0.05}
    if label == "echo_full":
        base["mode"] = "echo_full"
    elif label == "entropy_v2":
        base["mode"] = "entropy_v2"
        base["entropy_lambda"] = 0.20
        base["entropy_score_floor"] = -1.5
    elif label == "entropy_v3":
        base["mode"] = "entropy_v3"
        base["entropy_v3_h_threshold"] = 0.5
        base["entropy_v3_suppress_scale"] = 0.01
    with open(CTRL + ".tmp", "w") as f:
        json.dump(base, f)
    os.replace(CTRL + ".tmp", CTRL)


def tree_dump_offset():
    # NEVER os.remove() this file: the scheduler subprocess holds it open
    # for the whole server lifetime, and deleting it just orphans the fd --
    # writes keep succeeding but land on a deleted, invisible inode (hit
    # twice before, see mvss_ext/README.md). Track a byte offset instead
    # and only read what's new since this arm started.
    try:
        return os.path.getsize(TREE_DUMP_PATH)
    except OSError:
        return 0


async def flush(s):
    async with s.post("http://127.0.0.1:30000/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one(s, prompt, mt):
    async with s.post(URL, json={"text": prompt,
                                 "sampling_params": {"temperature": 0, "max_new_tokens": mt}}) as r:
        obj = await r.json()
    meta = obj.get("meta_info", {})
    return {"prompt": prompt, "text": obj.get("text", ""),
            "ntok": meta.get("completion_tokens", 0), "verify": meta.get("spec_verify_ct", 0)}


async def run_arm(s, label, prompts, mt):
    set_arm(label)
    await asyncio.sleep(0.3)
    await flush(s)
    start_off = tree_dump_offset()
    results = await asyncio.gather(*[one(s, p, mt) for p in prompts])
    # Each TREE_DUMP row is ONE draft_forward call over the WHOLE active
    # batch -- depths[0]["tokens"] etc. are already (orig_bs, ...) shaped,
    # i.e. one row already holds all N requests' trees for that decode step
    # together (not one row per request). Dispatching all N prompts
    # concurrently via asyncio.gather (no stagger) means they should land in
    # the scheduler's first batch together, so the FIRST tree-dump row is
    # depth-0 for (up to) all N requests in one shot.
    trees = []
    try:
        with open(TREE_DUMP_PATH) as f:
            f.seek(start_off)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if d.get("mode") == label:
                    trees.append(d)
    except FileNotFoundError:
        pass
    return results, trees


async def main():
    conn = aiohttp.TCPConnector(limit=100, force_close=True)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=300)) as s:
        prompts = [POOL[i % len(POOL)] for i in range(N)]

        set_arm("echo_full"); await asyncio.sleep(0.5); await flush(s)
        await asyncio.gather(*[one(s, p, 16) for p in prompts[:4]])  # global warm, discarded

        for label in ARMS:
            results, trees = await run_arm(s, label, prompts, MT)
            # First tree-dump row = first draft_forward call over the batch,
            # i.e. depth-0 trees for (up to) all N requests together. Later
            # rows are later decode steps as the batch shrinks (shorter
            # requests finish first). We keep everything captured -- the
            # render script picks out the widest/earliest row per "request
            # slot" (orig_bs index) it can find.
            out = {
                "arm": label,
                "n_requests": len(results),
                "n_tree_dumps": len(trees),
                "results": results,
                "trees": trees,
            }
            out_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "results", f"tree_dump_{label}{OUT_SUFFIX}.json")
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)
            print(f"[{label}] {len(results)} requests, {len(trees)} tree-dump rows captured -> {out_path}")


asyncio.run(main())
