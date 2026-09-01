# ECHO Implementation Notes: Fidelity, Bug, and Tuning

This document explains (1) where our implementation of ECHO's "Unified
Elastic Budget Scheduling" (Algorithm 1) departs from the paper's pseudocode
and why, (2) a real correctness bug we found and fixed in that
implementation, and (3) how the exposed hyperparameters were tuned. Written
for use as the methods-section grounding when describing the ECHO baseline
in a paper.

## 1. What the paper specifies

Algorithm 1 ("Unified Elastic Budget Scheduling") has two phases per
speculative-decoding call:

- **Phase 1 — Global Depth Extension.** At each of a small number of
  "significant" depths `D_sig`, evaluate every active row's cumulative path
  confidence against a per-depth threshold `tau_d`. Rows below threshold are
  truncated (stop extending). A shared budget pool `K_max` (proportional to
  batch size) is decremented by the per-step width cost (`W_topk`) for every
  row still active. This is a depth-pruning mechanism: it decides *how deep*
  each row is allowed to go.

- **Phase 2 — Opportunistic Width Expansion.** After the full depth loop
  completes, if the pool has leftover budget (because Phase 1 truncated more
  rows than expected), spend the surplus **widening** — not deepening —
  already-truncated rows' remaining candidate branches, capped by `W_max`.
  This is a genuinely distinct operation from Phase 1: it trades unused
  depth-budget for more candidates per position, not more positions.

The two phases operate on different axes (depth vs. width) and Phase 2 runs
strictly after Phase 1 finishes for the call.

## 2. Where our implementation departs from the pseudocode, and why

Our engine (`mvss_ext/sglang_budget_gate.py`, `BudgetGate.select()`) prunes
by **row** (whole draft paths), not by intra-row tree branch. SGLang's
EAGLE3 draft loop is not natively structured for true per-row dynamic
top-k — that would require ragged tensors / a per-row variable branching
factor inside `select_top_k_tokens`, which is a much deeper rewrite of the
draft loop than a budget-gating layer on top of it.

Given that constraint, our `echo_full` mode implements Phase 2's **intent**
(spend surplus budget on giving more rows a chance to advance, rather than
letting it sit idle or silently roll over to Phase 1's own survivors) as a
**row-level approximation**: when Phase 1 truncates more rows at a step than
the current slack strictly requires, the highest-confidence *cut* rows are
revived back into the active set for that step, up to the available slack.
This is not a literal reimplementation of ECHO's tree-widening mechanism —
it is a same-intent substitute forced by the row-granularity constraint of
the underlying draft loop. We call this out explicitly in the code (see the
`echo_full` docstring in `sglang_budget_gate.py`) rather than presenting it
as an exact match to the paper's Phase 2.

We also evaluated the reference implementation at
`https://github.com/Sylvan820/ECHO_transformers` before building our
version. We chose not to base our implementation on it: that repo's
mechanism is a simplified batch-level scheme and its authors do not discuss
hyperparameter calibration at all, so it offered no way to cross-check our
tau/budget values against anything grounded. We instead rebuilt directly
from Algorithm 1's pseudocode, preserving its per-row, per-depth structure
and its `K_max`-pool accounting, rather than adopting that repo's coarser
batch-level design.

## 3. A real bug we found in Phase-2 revival, and the fix

### Symptom

While comparing `echo_full` against an `eagle3_vanilla` baseline
(`mode="uniform"` — our own BudgetGate layer disabled, `mask =
torch.ones(...)` unconditionally), the two arms were producing
**byte-identical output** at every batch size we'd tested before this
investigation. This was initially misread as "the two policies happen to
converge" — actually incorrect, and directly caught and corrected
mid-project: `echo_full` implements a materially different budgeting
mechanism (tau-threshold cuts + revival) from `eagle3_vanilla`'s no-op at
this layer, so identical output across many measurements was a signal
something was broken, not a benign coincidence.

**Important scoping note, added after re-reading the EAGLE-3 paper
(arXiv:2503.01840) directly**: `eagle3_vanilla` (`mode="uniform"`) is NOT
a naive/static draft tree. EAGLE-3's paper states it "adopts the
context-aware dynamic draft tree proposed in EAGLE-2" — i.e. real EAGLE-3
already does its own confidence-based tree pruning, natively, inside
SGLang's stock `select_top_k_tokens` (imported separately in
`eagle_worker_v2.patched.py`, entirely independent of our `BudgetGate`).
Our `mode="uniform"` disables only our OWN additional gating layer on top
of that — it does not disable, and cannot disable, EAGLE-3's own native
pruning. `eagle3_vanilla`/`eagle3_depth8`/`eagle3_depth2` in this project
should therefore be read as "real EAGLE-3, including its own native
dynamic tree, with our extra BudgetGate layer contributing nothing
further" — not "a naive fixed/static tree with zero pruning of any kind."

This also means the two mechanisms differ in *timing*, not just in whether
gating happens: the EAGLE-3 paper describes EAGLE-2's pruning as happening
"at the end of the drafting stage" (prune the already-built tree), while
ECHO's Algorithm 1 (which our `echo_full` implements) prunes *incrementally
during* tree construction, at each significant depth, freeing that budget
for use as construction continues. A measured `echo_full` vs.
`eagle3_vanilla` difference is therefore not "gating vs. no gating" — it is
"incremental per-depth gating vs. native end-of-construction gating,"
a narrower and more precise claim than this document originally made.

### Root cause

The revival step's slack calculation was:

```python
slack = max_rows - kept
revive_idx = torch.topk(revival_scores, min(slack, n)).indices
mask[revive_idx] = True
```

`max_rows` at any given depth is the **remaining multi-step budget pool**
(`K_max` minus everything already spent across prior depths in this call),
not a per-step quantity. At `budget_depth=8` (this project's most-used
config), that pool is generous enough that `max_rows` almost always
exceeds the current step's row count `n` once a few rows have already
finished elsewhere. `min(slack, n)` then collapses to `n` — i.e. **every
row Phase 1 just cut gets unconditionally revived**, on nearly every gated
step.

We confirmed this directly by instrumenting confidence-vs-tau at the cut
decision point: across 441+ logged steps (HumanEval N=8 and Alpaca N=16),
the minimum surviving-row confidence was below `tau_at_depth` in
essentially every step (i.e. Phase 1's threshold rule was firing and
identifying rows to cut) — yet `keep_local.numel()` always equaled the
pre-cut row count. Zero net cuts, ever, at `budget_depth=8`. Phase 1's
tau-selectivity was computed correctly and then **unconditionally undone**
by Phase 2 before it could affect the final mask.

This means every `echo_full_bd8` measurement across this project's history
up to the fix — including every number in our earlier L40S results — never
actually exhibited real tau-selective behavior. It was functionally
indistinguishable from uniform allocation at the row-survival level, despite
running the full tau/revival code path.

### First fix attempt (rejected)

The first hypothesis was that revival needed a **per-step** cap: divide the
remaining pool by the number of steps remaining and use that as the
step's revival ceiling. We verified this arithmetically before deploying it:
at `budget_depth=8` on batches in our tested range, `remaining_pool /
remaining_steps` still worked out to 7–14 — still ≥ the row count at every
depth, so it would not have constrained anything either. Rejected before
it reached the server.

### Actual fix: cumulative per-call budget

Revival needed to be capped by how much it has spent **across the whole
call**, not divided per step. We added:

- A new gate field, `echo_revival_budget_frac` (default `0.25`): the
  fraction of `K_max` that Phase-2 revival may spend, cumulatively, over
  the entire draft call. The remaining `1 - echo_revival_budget_frac` of
  the pool is reserved for genuine Phase-1 depth-survival spend.
- A resettable per-call counter, `_revival_spent_this_call`, living on the
  `BudgetGate` instance. Because the gate is a **process-lifetime
  singleton** reused across every request (not re-instantiated per call),
  this counter must be explicitly reset to `0` by the worker at the start
  of every draft call — otherwise spend leaks across unrelated requests
  and silently undercounts every revival after the first call. This is
  done once, right after the worker computes the call's `K_max`.
- `select()` gained a new parameter, `step_revival_cap`, carrying `K_max`
  **unchanged** at every depth of the call (not a per-step or
  remaining-budget quantity, despite superficially resembling one — kept
  for call-site continuity). Revival's effective per-step allowance is
  `max(echo_revival_budget_frac * K_max - _revival_spent_this_call, 0)`,
  and every row actually revived increments the counter.
- The old unbounded path (`step_revival_cap=None`) is preserved as the
  default for any caller that hasn't been updated, so this is opt-in
  rather than a silent behavior change for other call sites.

Both fixes (dataclass fields, `select()` signature, and revival logic) live
in `mvss_ext/sglang_budget_gate.py`; the worker-side counter reset and the
`step_revival_cap=K_max` call-site update live in
`mvss_ext/eagle_worker_v2.patched.py`.

### Verification after the fix

- **N=1**: `echo_full_bd8`, `echo_full_bd2`, and `eagle3_vanilla` are
  expected to be identical at N=1 — this is correct, unrelated behavior,
  caused by a separate `min_active=1` guard in `select()` that skips
  tau-threshold checks entirely below the minimum active row count. Not a
  residual instance of the bug.
- **N=4, single-group check across HumanEval/GSM8K/Alpaca**: after the fix,
  `echo_full_bd8`/`echo_full_bd2` measurably diverge from
  `eagle3_vanilla`'s MAT on all three datasets (previously byte-identical
  across the board). `echo_full_bd8` shows a small, consistent edge over
  vanilla EAGLE3 (roughly +0.4–0.5 percentage points of utilization, see
  below), in the expected direction: tau-selective cuts plus capped
  revival should trade a few low-confidence tokens for slightly better
  average depth-efficiency.
- **`echo_full_bd2`** (tighter budget) shows *lower* utilization than
  `bd8` at every dataset tested — expected, since a smaller pool revives
  fewer rows and more truncations stick.

## 4. Utilization metric

Following the paper's convention, we report **utilization = MAT / max_depth**,
where `max_depth = speculative_num_steps + 1` (the root/verified token plus
every draft-tree level) — the same fixed tree architecture for every arm; only
the budget policy governing which rows reach that depth differs. This
isolates policy quality from raw acceptance length, which is also driven by
task difficulty and model pairing.

## 5. Hyperparameters and how they were set

| Parameter | Default | How set |
|---|---|---|
| `budget_depth` | 8 (also tested: 2) | Matches `speculative_num_steps=8`; `bd2` is a deliberately tight-budget ablation to observe revival behavior under scarcity. |
| `tau` (per-depth threshold schedule) | `{0: 0.20, 2: 0.35, 4: 0.50}` | Calibrated from measured confidence-vs-acceptance correlation on real decode traces (`results/feature_log_uniform.jsonl`, mode=uniform to avoid gate-selection bias in the calibration data itself), not guessed. |
| `echo_revival_budget_frac` | 0.25 | **Not swept** — this is the value introduced by the bug fix above. It was chosen to reserve the majority (75%) of the pool for genuine Phase-1 depth-survival spend while still allowing Phase 2 to do *some* width recovery, as a reasonable first split. The immediate goal at the time was confirming tau-selectivity survives to the final mask at all (it previously didn't, at any value, due to the bug) — not tuning this specific fraction. This is a documented open item, not a finished sweep. |
| `min_active` | 1 | Below this many active rows, `select()` skips gating entirely and keeps everyone — avoids gating overhead/noise on trivially small batches; this is also why all arms are identical at N=1. |

Other modes in the same file (`entropy_gate`, `entropy_v4`–`v10`, `priced`,
`priced_v2`, etc.) have their own hyperparameters, most of which **were**
swept against real measured data (documented inline in
`sglang_budget_gate.py`'s per-field comments, e.g. `revival_scale=0.10` from
a 5-point grid sweep, `entropy_score_floor=-1.5` from a 5-point sweep,
`entropy_gate_h_cutoff=1.35` from a 45-bin real no-spec-server comparison).
`echo_revival_budget_frac` is the one exception worth flagging explicitly in
a paper's limitations/future-work section: it is a reasoned default, not an
empirically swept optimum.

## 6. Honest characterization for the paper

- Our `echo_full` reproduces Algorithm 1's Phase 1 (per-row, per-depth
  tau-threshold pruning against a shared `K_max` pool) faithfully.
- Our Phase 2 is a **row-granularity approximation** of the paper's
  branch-level width expansion, not a literal implementation — a
  consequence of the underlying draft-loop architecture, disclosed as such
  in the code and here.
- We found and fixed a genuine accounting bug in Phase 2 that had
  previously made it revive essentially every truncated row unconditionally,
  erasing Phase 1's selectivity. This means any results generated before
  the fix (all of this project's L40S numbers, and early H100 numbers) do
  not reflect real ECHO-style dynamic budgeting — they reflect what is
  effectively uniform allocation with unused gating code paths. All numbers
  reported after the fix (H100, Qwen3-32B, this document's date onward) do.
- The paper's reported ≥10% improvement over vanilla EAGLE3 is a comparison
  we have not yet reproduced at that magnitude; our post-fix measurements
  show a smaller, single-digit-percent utilization edge for `echo_full_bd8`
  over `eagle3_vanilla`. Plausible contributing factors, not yet
  distinguished: (a) the row- vs. branch-granularity approximation in our
  Phase 2, (b) an untuned `echo_revival_budget_frac`, (c) model/dataset
  differences from the paper's own evaluation setup. This gap is worth
  stating plainly rather than implying full fidelity to the paper's
  reported numbers.
