# entropy_v4: per-step confidence floor

## Origin

Proposed as a scoped-down version of a "Lookahead Pruning" idea: attach a
lightweight signal to the draft model that terminates a branch the instant
its *local* confidence collapses, instead of waiting for a slower/cumulative
signal to catch up. The original proposal called for a trained mid-layer
classifier head plus dynamic tensor packing (reclaiming a terminated
branch's memory slots mid-forward-pass) — that requires ragged/variable-shape
batching inside a single draft-model forward pass, which is out of scope for
this codebase (same class of rewrite as the original A* proposal and
`entropy_v3`'s width-narrowing — see `sglang_budget_gate.py`'s module
docstring). `entropy_v4` keeps the *behavioral* idea — react to a local
confidence signal, not a smoothed/cumulative one — but implements it with a
signal SGLang already computes, no new training, no shape changes.

## What entropy_v2 does

`entropy_v2`'s keep/cut decision is a floor on a **cumulative** score:

```python
score = (log(confidence) - entropy_lambda * entropy_sum) / depth
mask = score > entropy_score_floor   # default -1.5
```

- `confidence` is the running *product* of every step's top-1 probability
  along the path so far (it only ever shrinks).
- `entropy_sum` is the running *sum* of per-step entropy.
- Both terms are divided by `depth`, i.e. length-normalized.

This means one bad step gets averaged against every prior good step. A
branch that was very confident at depths 0–2 and suddenly uncertain at depth
3 can still clear the floor, because the cumulative average hasn't caught up
yet.

## What entropy_v4 does differently

`entropy_v4`'s keep/cut decision ignores the cumulative score entirely and
looks only at **this step's own top-1 probability**:

```python
mask = step_top1 > entropy_v4_pmax_floor   # default 0.15
```

`step_top1` is the draft model's top-1 candidate probability for *this
depth only* — non-cumulative, already computed by the worker for
`entropy_v1`/`entropy_v2` (it feeds `entropy_v1`'s `tau_ratio` rule) and now
reused as-is for `entropy_v4`. No new tensor, no new instrumentation.

**The practical difference:** a branch that was confident for three depths
and then collapses at depth 4 is cut *immediately* by `entropy_v4`, but can
survive several more depths under `entropy_v2` because the cumulative
average is still being propped up by the earlier good steps.

| | entropy_v2 | entropy_v4 |
|---|---|---|
| Signal | cumulative (product of all steps so far, length-normalized) | per-step (this depth only, non-cumulative) |
| Reacts to a single bad step | slowly — diluted by history | immediately |
| Reacts to a single good step after bad ones | slowly — history still low | immediately (branch can survive again once step_top1 recovers) |
| New tensors/instrumentation | entropy_sum accumulator (pre-existing) | none — reuses step_top1, already computed |
| Ranking under the hard budget cap | cumulative score | cumulative `confidence` (unchanged from every other mode) |

Row-*ranking* under the shared budget cap (which contested rows win when too
many pass the floor) is untouched in `entropy_v4` — only the keep/cut floor
itself changed. This isolates "which signal decides cut" as the one new
variable, same discipline used for `entropy_v3`'s isolation of
width-narrowing.

## Threshold calibration

`entropy_v4_pmax_floor = 0.15`, derived from real data
(`results/feature_log_uniform.jsonl`, 14,738 rows), not guessed. Bucketing
`pmax_min` (the worst single-step top-1 probability seen in a request)
against `accept_len` gives a clean, monotonic gradient with no cliff:

| pmax_min bucket | mean accept_len |
|---|---|
| [0.1, 0.2) | 2.87 |
| [0.2, 0.3) | 3.23 |
| [0.3, 0.4) | 3.66 |
| [0.4, 0.6) | 3.97 |
| [0.6, 1.0) | 4.40 |

0.15 sits just below the [0.1, 0.2) bucket's lower edge — deliberately
conservative on a first pass, since that bucket still averages 2.87 accepted
tokens (i.e. often still worth keeping).

For reference, per-request feature correlations with `accept_len` from the
same dataset:

| feature | r |
|---|---|
| `pmax_mean` | **+0.449** |
| `h_mean` (used by entropy_v2's entropy term) | −0.479 |
| `margin_mean` (top1 − top2) | +0.418 |
| `h_min` | −0.419 |
| `pmax_min` | +0.320 |
| `depth_reached` | +0.215 |

`pmax` was chosen for `entropy_v4` specifically because `step_top1` (its
step-local form) was already computed and plumbed through the worker for
`entropy_v1`/`entropy_v2` — not because it's the single strongest feature
(`h_mean` edges it out on magnitude; margin, the proposal's original
suggestion, is weaker than both).

## Implementation

- `mvss_ext/sglang_budget_gate.py`: new `entropy_v4_pmax_floor: float = 0.15`
  field, wired through `from_dict`; new `elif self.mode == "entropy_v4":`
  branch in `select()` using `step_top1` directly.
- `mvss_ext/eagle_worker_v2.patched.py`: added `"entropy_v4"` to the two
  mode-check tuples that compute/narrow `step_top1` and `cur_entropy_sum`
  alongside `entropy_v1`/`entropy_v2` (worker lines ~980, ~1029) — without
  this, `select()` would receive `step_top1=None` and silently degrade to a
  no-op.
- Unit-verified in isolation before touching the live server: a synthetic
  5-row batch with `step_top1 = [0.9, 0.5, 0.2, 0.1, 0.05]` and floor 0.15
  correctly kept the top 3 rows and cut the bottom 2.

## Status

Implemented, installed, and running a throughput/MAT comparison sweep
against `echo_full` and `entropy_v2` (n=[64,128] × rate=[4,8,16], NPASS=5
medians, Alpaca chat prompts — see `scripts/diag_entropy_v4.py`). Results
pending; will be appended here once the sweep completes.
