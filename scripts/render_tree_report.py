#!/usr/bin/env python3
"""Build the data payload for the tree-comparison HTML report.

For each of the 16 requests x 3 arms (echo_full/entropy_v2/entropy_v3), walks
the real captured draft tree (results/tree_dump_{arm}.json, from
scripts/example_tree_dump.py) and extracts, per depth:
  - the row's live candidate count (8 at depth0, up to 64=topk*topk after)
  - whether the row was cut (all scores == -1e9 sentinel) at that depth
  - the single best-scoring token/text at that depth (the "spine" the batch
    gate actually let through), for a readable at-a-glance tree
  - the full top-8 alternatives at that depth (for the expandable detail)

Depth-0 tokens/scores are (8,) per request -- topk fresh candidates from the
verified prefix. Depth>=1 tokens/scores are (64,) = 8 surviving parents x 8
children each; parents[d] (8,) says which of depth d-1's 8 *selected* slots
each of the 8 kept branches descends from (organize_draft_results' own
compaction happens after tree_dump captures the RAW pre-compaction arrays, so
we reconstruct the best local branch by decoding the flat scores per parent
block, matching the gate mechanism itself).

accept_lens is the real, verify-time count of how many drafted tokens survived
rejection sampling for that request -- ground truth, not inferred.

Output: results/tree_report_data.json, consumed by the HTML report.
"""
import json
import os

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
ARMS = ["echo_full", "entropy_v2", "entropy_v3"]
CUT_SENTINEL = -1e8  # scores below this are the gate's -1e9 cut fill
DATASET = os.environ.get("TREE_DUMP_DATASET", "alpaca")
IN_SUFFIX = f"_{DATASET}"
OUT_NAME = f"tree_report_data_{DATASET}.json"

from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")


def decode(tok_id):
    return TOK.decode([tok_id])


def best_children_of(tokens64, scores64, parent_slot):
    """depth>=1: tokens/scores are 64 = 8 parents x 8 children, flattened.
    Return this parent slot's 8 (token, score) children, best first."""
    start = parent_slot * 8
    toks = tokens64[start:start + 8]
    scs = scores64[start:start + 8]
    pairs = sorted(zip(toks, scs), key=lambda x: -x[1])
    return pairs


def walk_request(tree, req_idx, echo_tree=None):
    """Returns a list of depth-records for one request's tree, following the
    single best-scoring branch at each depth (the spine), plus per-depth
    alternatives and cut status. If echo_tree is given (comparing a non-echo
    arm against echo_full), also flags whether the FULL flattened
    token/score arrays at that depth differ from echo_full's -- this can be
    True even when the spine (best token) happens to match, since a policy
    like entropy_v3 can reshape the non-top1 candidate mass without changing
    which token wins the argmax."""
    depths = tree["depths"]
    num_steps = len(depths)
    out = []
    parent_slot = None  # which of depth d-1's 8 kept slots we're descending from
    cut_at = None
    for d in range(num_steps):
        dep = depths[d]
        tokens = dep["tokens"][req_idx]
        scores = dep["scores"][req_idx]
        flat_scores = [s for row in scores for s in row] if isinstance(scores[0], list) else scores
        flat_tokens = tokens if not isinstance(tokens[0], list) else [t for row in tokens for t in row]

        is_cut = all(s < CUT_SENTINEL for s in flat_scores)
        if is_cut and cut_at is None:
            cut_at = d

        diverges = False
        if echo_tree is not None:
            e_dep = echo_tree["depths"][d]
            e_scores = e_dep["scores"][req_idx]
            e_flat_scores = [s for row in e_scores for s in row] if isinstance(e_scores[0], list) else e_scores
            diverges = flat_scores != e_flat_scores

        if d == 0:
            pairs = sorted(zip(flat_tokens, flat_scores), key=lambda x: -x[1])
            best_tok, best_score = pairs[0]
            alts = pairs[:8]
            parent_slot = 0  # best is slot 0 after argsort; track index into pairs order
            best_rank = 0
        else:
            if is_cut:
                alts = []
                best_tok, best_score = None, None
            else:
                pairs = best_children_of(flat_tokens, flat_scores, parent_slot)
                best_tok, best_score = pairs[0]
                alts = pairs
                best_rank = 0

        out.append({
            "depth": d,
            "cut": is_cut,
            "diverges": diverges,
            "best_token": best_tok,
            "best_text": decode(best_tok) if best_tok is not None else None,
            "best_score": best_score,
            "alts": [
                {"token": t, "text": decode(t), "score": s}
                for t, s in (alts if not is_cut else [])
            ] if not is_cut else [],
        })
        if not is_cut:
            parent_slot = best_rank  # descend via depth d's best-scoring output slot
    return out, cut_at


def main():
    raw = {}
    dump_meta = {}
    for arm in ARMS:
        path = os.path.join(RESULTS, f"tree_dump_{arm}{IN_SUFFIX}.json")
        with open(path) as f:
            d = json.load(f)
        raw[arm] = d
        dump_meta[arm] = d["trees"][0]

    echo_tree = dump_meta["echo_full"]

    arm_data = {}
    for arm in ARMS:
        d = raw[arm]
        tree = dump_meta[arm]  # first captured row = depth-0..7 for all 16 requests together
        accept_lens = tree["accept_lens"]
        requests = []
        for req_idx in range(tree["orig_bs"]):
            cmp_tree = echo_tree if arm != "echo_full" else None
            depth_records, cut_at = walk_request(tree, req_idx, echo_tree=cmp_tree)
            requests.append({
                "req_idx": req_idx,
                "prompt": d["results"][req_idx]["prompt"],
                "generated_text": d["results"][req_idx]["text"],
                "ntok": d["results"][req_idx]["ntok"],
                "verify_ct": d["results"][req_idx]["verify"],
                "accept_len": accept_lens[req_idx],
                "cut_at_depth": cut_at,
                "depths": depth_records,
            })
        arm_data[arm] = {
            "n_requests": tree["orig_bs"],
            "num_steps": tree["num_steps"],
            "topk": tree["topk"],
            "requests": requests,
        }

    out_path = os.path.join(RESULTS, OUT_NAME)
    with open(out_path, "w") as f:
        json.dump(arm_data, f, indent=1)
    print(f"wrote {out_path}")
    for arm in ARMS:
        cuts = [r["cut_at_depth"] for r in arm_data[arm]["requests"]]
        print(f"  {arm}: cut_at_depth per request = {cuts}")
        if arm != "echo_full":
            div_counts = [sum(1 for dep in r["depths"] if dep["diverges"]) for r in arm_data[arm]["requests"]]
            print(f"  {arm}: depths diverging from echo_full per request = {div_counts}")


if __name__ == "__main__":
    main()
