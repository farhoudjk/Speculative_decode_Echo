"""Budget-constrained draft-allocation policies.

Fixes the structural flaw in the earlier comparison: previously the gate only
truncated rows and nothing consumed the freed capacity, so gating could only
remove work. ECHO's actual mechanism is a *budget pool* -- cap total draft
work at K_max and reallocate what truncation frees, letting high-confidence
rows extend deeper than they otherwise would.

All three policies here spend the SAME budget:

    K_max = orig_batch_size * budget_depth        (units: row-steps)

The draft loop is allowed to run to max_depth (> budget_depth), so a row that
survives gating reaches deeper than it could under uniform allocation. The
policies differ only in WHICH rows get that depth.

  uniform : no selection. Every row advances together until the budget runs
            out, so all rows reach exactly budget_depth. This is the
            no-scheduling control.

  echo    : per-depth absolute thresholds tau_d, evaluated only at sparse
            "significant" depths D_sig. This is the paper's real gate, not
            the Fixed-Threshold ablation (one tau at every depth) used in the
            previous round of experiments.

  mvss    : batch-relative quantile cutoff. Selection by rank within the
            current batch rather than against a pre-calibrated constant.

  priced  : budget-derived cutoff -- the shadow-price form. A row is kept iff
            it clears a low absolute quality floor AND the pool can still
            afford it. Crucially there is NO fixed fraction: when budget has
            slack every qualifying row is kept, and rationing engages only as
            the pool depletes. This fixes the defect measured in `mvss`, which
            cuts half the batch at every depth regardless of scarcity and so
            leaves ~50% of the budget unspent while starving most requests to
            depth 1-2. Under slack `priced` reduces to `uniform`; under
            pressure it rations by confidence; with a high floor it approaches
            `echo`. Both other policies are special cases.

  priced_v2 : `priced_scaled` + revival, but revival no longer erases the
            floor's selectivity. Diagnosed cause of priced_scaled_full
            collapsing onto echo_full (see results/diagnostic_report.html):
            Priority-2 revival in `priced_scaled_full` is unconditional --
            ANY cut row gets backfilled the moment there's slack, and at
            shallow depths slack >= n essentially always, so 100% of what
            the floor just cut comes right back and the two arms end up
            selecting byte-identical rows. Two independent fixes, both
            applied here:
              1. Revival floor: a cut row is only eligible for revival if it
                 clears `revival_scale * tau_at(depth)` (revival_scale >
                 floor_scale). This keeps hopeless rows -- the ones the
                 selection floor exists to cut -- cut regardless of slack,
                 instead of letting revival unconditionally override the
                 floor's judgment.
              2. Slack cap: at most `revival_frac` of the freed slack is
                 spent reviving width THIS step; the rest is deliberately
                 left unspent this round so it rolls over to depth
                 extension for survivors next step (Priority 1's mechanism),
                 rather than all of it being spent on width every single
                 step. revival_frac=1.0 recovers priced_scaled_full's
                 all-slack behaviour; revival_frac=0.0 recovers plain
                 priced_scaled (no revival at all).
            Both knobs default to values that keep priced_v2 strictly more
            conservative than priced_scaled_full's revival while still
            doing SOME width recovery, so it's a real third point between
            priced_scaled (no revival) and priced_scaled_full (full revival).

  echo_full : "Real ECHO" -- adds Priority-2 width expansion on top of `echo`.
            Every mode above already does ECHO's Priority 1 (freed budget
            extends surviving rows deeper) implicitly, since all four modes
            draw from the same shared K_max pool. What none of them do is
            Priority 2: when truncation frees more budget at this step than
            the survivors can use, ECHO spends the surplus WIDENING the tree
            (more candidate branches) rather than only deepening. This
            engine truncates by ROW (whole draft paths), not by intra-row
            tree branch, so true dynamic per-row topk widening is not
            available without much deeper surgery into the draft loop. The
            approximation implemented here: when tau_d truncates more rows
            than the current step's slack requires, the highest-confidence
            CUT rows are revived up to that slack -- i.e. surplus budget goes
            to admitting more currently-active rows this round (width) rather
            than sitting unused or silently rolling over to next-step depth
            extension for the existing survivors alone (Priority 1's default
            behaviour under every mode above). This is a genuine
            approximation of Priority 2's INTENT (spend surplus on width, not
            just depth) under a row-granularity constraint, not a literal
            reimplementation of ECHO's tree-widening mechanism.

  entropy_v2 : Fixes entropy_v1's measured-inert pruning rule. entropy_v1
            scored paths by a length-normalized, entropy-penalized score
            but only used it to rank contested rows under the hard cap --
            actual selection was tau_ratio (keep iff step_top1 >=
            tau_ratio * this step's BATCH-MAX step_top1), which turned out
            to pass ~100% of rows at n=128 (someone in a 128-row batch is
            almost always near-certain, so 10% of that max is a low bar --
            see scripts/diag_entropy_full_scaling.py's real gate stats,
            pass_rate=1.000 at every depth). entropy_v2 drops tau_ratio and
            makes `score` the actual keep/cut rule via entropy_score_floor,
            an ABSOLUTE cutoff -- can't wash out at batch scale the way a
            relative-to-batch-max rule does. Calibrated from a real
            measured H-vs-acceptance correlation (see "Entropy vs
            Acceptance" section below), not guessed.

  entropy_v3 : entropy_v1/v2 both only ever filter rows AFTER generation --
            greedy top-1 sampling picks the token, entropy just judges the
            row's fate afterward. entropy_v3 instead acts at GENERATION
            time: before each depth's select_top_k_tokens call, a row whose
            entropy over its OWN freshly-sampled topk distribution is
            already low (confident) has its non-top1 candidate columns
            suppressed (see BudgetGate.narrow_width), so select_top_k_tokens'
            own global top-k re-selection naturally starves that row's
            redundant alternate branches and gives the reclaimed width to
            rows that were actually uncertain. Row-survival selection itself
            is UNCHANGED from echo_full (same tau/revival rule) -- isolating
            width-narrowing as the one new variable. Does not introduce
            per-row variable topk (ragged tensors, true dynamic branching --
            out of scope, same category of rewrite as the original "Entropy-
            Guided A*" proposal); topk stays fixed, only how much of each
            row's fixed topk budget carries real probability mass changes.

Every policy is additionally hard-capped: if more rows pass its rule than the
remaining budget allows, the highest-confidence rows win. That cap is what
makes the arms comparable -- equal compute, different distribution.

Dynamic budget (opt-in, orthogonal to `mode`): K_max = batch * budget_depth
is a single static constant applied identically regardless of batch size or
arrival rate. `results/regime_diag.json` measured the actual resource
headroom across n=[32,64,128,256] x rate=[4,8,16]: SM utilization saturates
by n=64 and stays flat (94-98%) through n=256, so this workload is
compute-bound almost everywhere and extra draft depth isn't "spending spare
compute" in the way budget_depth implicitly assumes once n passes ~64. KV
cache occupancy, by contrast, climbs ~linearly with n (0.10 at n=32 to 0.96
at n=256 rate=16) -- that's the resource actually being spent by wider/deeper
speculation, and the one with a real ceiling (an exhausted pool forces
eviction/preemption, not just a missed accept). `BudgetGate.dynamic_budget`
scales budget_depth down as measured KV occupancy rises (see
`effective_budget_depth`), so the pool stays generous when there's slack
(small n, matching every arm's existing behavior) and tightens automatically
under real pressure (large n) instead of needing a hand-picked constant per
cell. Off by default; every mode's existing results are reproduced exactly
until `dynamic_budget=true` is set in the control file.

TESTED AND REJECTED (scripts/diag_priced_v2_dynamic_budget.py, n=[64,128] x
rate=[4,8,16], NPASS=5 medians): scaling budget_depth down under KV pressure
is a net negative versus leaving budget_depth static, not merely a smaller
edge. depth_min_scale=0.5 caused a severe MAT/throughput collapse (-12% to
-16% vs echo_full at n=128) -- the average row survived only 2 of 8 draft
steps under pressure, short of even the depth-2 tau checkpoint. Raising
depth_min_scale to 0.75 (floor at budget_depth=3 of 8) fixed the collapse but
not the direction: priced_v2_dyn still lost to BOTH static priced_v2 and
echo_full in every one of the 5 cells actually completed (n=64 rate=[4,8,16],
n=128 rate=[4,8]) -- including n=64, where KV occupancy is low enough
(regime_diag.json: mean 0.21-0.25) that dynamic_budget should have been a
near no-op. That it hurt there too indicates the mechanism itself is
counterproductive for this policy, not just under-tuned: priced_v2's edge at
n=128 comes from its confidence-gated, slack-capped revival (see priced_v2's
own docstring above) doing useful work under exactly the KV pressure this
knob throttles it away from. Left in the code (default off) as a documented
negative result and a working example of the mechanism, not as something to
re-enable without a different design (e.g. scaling revival_frac specifically,
rather than the whole budget_depth pool, under KV pressure -- untried).

Entropy vs Acceptance (results/feature_log_uniform.jsonl, n=14738 decode
steps, mode=uniform to avoid gate-selection bias): real measured correlation
between draft-time entropy/confidence and the target model's actual verified
accept_len. Pearson r(H_mean, accept_len)=-0.478, r(Pmax_mean, accept_len)=
+0.449 -- moderate-to-strong, near-monotonic when binned by entropy
quantile (mean accepted length 4.77 tokens at lowest H down to 2.32 at
highest H). This is the empirical grounding entropy_v2's
entropy_score_floor default (-1.0) was calibrated from -- see that mode's
docstring above. Validates entropy-aware gating as an idea independent of
any one implementation; entropy_v1's failure to show an edge was a gate
DESIGN problem (inert tau_ratio pruning), not evidence against the
underlying signal.
"""
from __future__ import annotations

import json as _json_dbg
import os
import threading as _threading_dbg
from dataclasses import dataclass, field

import torch

# Opt-in diagnostic instrumentation (GATE_DEBUG_STATS=1): records the REAL
# per-call kept-row count for each policy at the point select() actually
# decides it, keyed by (mode, depth). Added to settle whether priced_scaled
# / priced_scaled_full and echo_full really do keep different numbers of
# rows in practice, after discovering the server's own
# spec_num_proposed_drafts metric is a static formula
# (verify_ct * (speculative_num_draft_tokens - 1)) that cannot reflect gate
# behavior at all. Off by default -- zero cost unless explicitly enabled.
_DEBUG_STATS_ON = os.environ.get("GATE_DEBUG_STATS") == "1"
_DEBUG_STATS_PATH = os.environ.get("GATE_DEBUG_STATS_PATH", "/home/ubuntu/sglang_work/gate_debug_stats.json")
_debug_lock = _threading_dbg.Lock()
_debug_stats: dict = {}
_debug_call_count = 0


def _record_debug(mode, depth, n, max_rows, kept_before_cap, kept_final):
    global _debug_call_count
    key = f"{mode}|depth{depth}"
    with _debug_lock:
        d = _debug_stats.setdefault(key, {
            "calls": 0, "sum_n": 0, "sum_max_rows": 0,
            "sum_kept_before_cap": 0, "sum_kept_final": 0,
            "cap_bound_calls": 0, "slack_calls": 0,
        })
        d["calls"] += 1
        d["sum_n"] += n
        d["sum_max_rows"] += max_rows
        d["sum_kept_before_cap"] += kept_before_cap
        d["sum_kept_final"] += kept_final
        if kept_before_cap > max_rows:
            d["cap_bound_calls"] += 1
        else:
            d["slack_calls"] += 1
        _debug_call_count += 1
        if _debug_call_count % 200 == 0:
            try:
                with open(_DEBUG_STATS_PATH, "w") as f:
                    _json_dbg.dump(_debug_stats, f, indent=1)
            except OSError:
                pass


def _parse_tau(spec: str) -> dict:
    """'0:0.2,2:0.35,4:0.5' -> {0:0.2, 2:0.35, 4:0.5}"""
    out = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        d, t = part.split(":")
        out[int(d)] = float(t)
    return out


def _tau_at(tau: dict, depth: int) -> float:
    """Step-hold interpolation for depths not directly calibrated: use the
    most recently calibrated depth at or before `depth`, or the first
    calibrated value if `depth` precedes all of them. Requires no new
    calibration data -- reuses the existing sparse-depth measurements to give
    every depth a value, for the `echo_dense` ablation."""
    known = sorted(tau)
    if depth in tau:
        return tau[depth]
    prior = [d for d in known if d <= depth]
    return tau[prior[-1]] if prior else tau[known[0]]


@dataclass
class BudgetGate:
    mode: str = "uniform"                 # uniform | echo | mvss | priced | priced_scaled | priced_scaled_full | priced_v2 | echo_full | echo_dense
    budget_depth: float = 4.0             # K_max = batch * budget_depth
    # CALIBRATED (this default was previously {0:0.20, 2:0.35, 4:0.50} --
    # that value was INCREASING with depth, backwards relative to how
    # per-row cumulative confidence actually behaves (it decays with depth
    # as more per-step probabilities get multiplied in), and no script in
    # this repo could be found that actually derived it from
    # feature_log_uniform.jsonl despite an inline doc claiming it was
    # "calibrated... not guessed" -- untraceable, likely stale/wrong).
    #
    # Every measurement script in this project had instead been passing
    # {0:0.725, 2:0.124, 4:0.011} directly in their control-file writes
    # (bypassing this default entirely), which got the DIRECTION right
    # (decreasing) but was itself never validated against real
    # confidence-vs-acceptance data either.
    #
    # This value replaces both: derived from a purpose-built calibration
    # pass (mvss_ext/eagle_worker_v2.patched.py's tau_calib.jsonl logging,
    # added specifically for this -- the existing FEATURE_LOG mechanism
    # only captures per-request AGGREGATES like h_mean/pmax_mean across all
    # depths reached, not per-depth confidence at fixed depths, so it could
    # not answer this question). Method: fired real N=16-concurrent uniform-
    # mode traffic (scripts/collect_tau_calib_data.py) across HumanEval/
    # GSM8K/Alpaca (mixed, per this project's own multi-dataset calibration
    # convention), logged each row's confidence at depths 0/2/4 joined
    # against its real accept_len, n=21332 rows/depth (63996 total). For
    # each depth d, searched the threshold on that depth's OWN confidence
    # maximizing Youden's J (sensitivity + specificity - 1) for predicting
    # accept_len > d -- i.e. "would cutting here have cost us anything."
    #
    # Depth 0 is a special case: accept_len > 0 was true for LITERALLY
    # EVERY row in the calibration set (base rate 1.000) -- every drafted
    # request accepts at least one token, so there is no way to derive a
    # discriminative threshold from that target at depth 0. Used the next
    # meaningful target instead: depth-0 confidence predicting accept_len >
    # 2 (survival to the NEXT calibrated checkpoint) -- real signal there
    # (Pearson r=0.638 between depth-0 confidence and accept_len).
    #
    #   depth   tau     Youden's J   accuracy   (target predicted)
    #     0    0.360      0.471         --      accept_len > 2
    #     2    0.069      0.479        73.8%     accept_len > 2 (own)
    #     4    0.039      0.635        81.6%     accept_len > 4 (own)
    #
    # Both J values (~0.47-0.64) confirm real, usable confidence-vs-
    # acceptance separation exists at every depth -- this was the central
    # claim ECHO_IMPLEMENTATION_NOTES.md made without a citation; it is now
    # actually backed by data. Not yet re-validated on Qwen or other draft
    # models -- recalibrate via the same script for a new (base, draft)
    # pairing, same rule as entropy_gate_h_cutoff/entropy_v6_h_ref.
    tau: dict = field(default_factory=lambda: {0: 0.36, 2: 0.07, 4: 0.04})
    mvss_quantile: float = 0.5
    tau_floor: float = 0.02               # `priced`: absolute hopeless-row cutoff
    floor_scale: float = 0.05             # `priced_scaled` / `priced_v2`: floor = floor_scale * tau_at(depth)
    min_active: int = 1
    # revival_scale=0.10 (was 0.20): swept scripts/diag_revival_sweep.py
    # (5-point grid, n=64 rate=8) -- 0.10 gave +2.05% throughput/+0.37% MAT
    # vs echo_full, clearly best of the grid (0.20 baseline was -0.25%/
    # +0.51%; 0.35 and revival_frac variants all <1.2%). Validated across
    # n=[64,128] x rate=[4,8,16] (scripts/diag_revival_scale010_validate.py):
    # holds up cleanly at n=64 (all 3 rates positive, +0.33% to +2.12%) but
    # does NOT fix the n=128 sign-flip -- still -2.2% at rate=4 and rate=16,
    # +2.92% at rate=8, nearly identical in magnitude to the ORIGINAL
    # revival_scale=0.20 n=128 sign-flip this investigation started from.
    # Keep as the new default (strict improvement, no regression found) but
    # n=128 remains an open problem this knob alone doesn't solve.
    revival_scale: float = 0.10           # `priced_v2`: revival floor = revival_scale * tau_at(depth); must be > floor_scale
    revival_frac: float = 0.5             # `priced_v2`: fraction of freed slack spendable on width revival per step
    # `echo_full`'s own revival cap, separate from priced_v2's revival_frac
    # above (different mechanism, different unit -- see step_revival_cap's
    # docstring on select() for the bug this fixes): at budget_depth values
    # large relative to batch size (e.g. budget_depth=8 on an 8-row batch,
    # this project's most-used config), K_max = batch*budget_depth is so
    # generous that no PER-STEP division of the remaining pool ever binds
    # (confirmed empirically: dividing by remaining_steps still yielded a
    # per-step cap >= the row count at every depth). The real defect is
    # unbounded CUMULATIVE revival across the whole draft call, not a wrong
    # per-step split -- so this caps total row-steps revival may spend
    # across the ENTIRE call to `echo_revival_budget_frac * K_max`, tracked
    # via a running `_revival_spent` counter in the worker (separate from
    # `_budget_used`, which already tracks Priority-1 survival cost). 0.25
    # reserves 75% of the pool for genuine Priority-1 depth-survival,
    # letting Priority 2 spend the rest -- UNVALIDATED default, not swept;
    # first goal is confirming tau-selectivity survives to the final mask
    # at all, not tuning this value.
    echo_revival_budget_frac: float = 0.25
    # Cumulative row-steps Priority-2 revival has spent THIS draft call.
    # Caller (worker) MUST reset to 0 at the start of every draft call --
    # this gate instance is a process-lifetime singleton reused across many
    # separate requests/batches, so without an explicit per-call reset this
    # would leak spend across unrelated calls and undercount every
    # revival's real budget after the first call. repr=False: transient
    # bookkeeping, not part of the gate's identity -- keeps the existing
    # "[BUDGET] gate switched: BudgetGate(...)" log line unchanged.
    _revival_spent_this_call: int = field(default=0, repr=False)

    # Dynamic budget: scale budget_depth down as KV cache occupancy rises,
    # instead of using the static K_max = batch * budget_depth at every batch
    # size / arrival rate. Measured motivation (results/regime_diag.json):
    # SM% saturates by n=64 and stays flat to n=256 -- compute is not the
    # binding constraint in this workload -- while KV occupancy climbs
    # ~linearly with n (0.10 at n=32 -> 0.96 at n=256, rate=16), so KV
    # headroom is the resource whose scarcity should actually gate how much
    # extra draft depth/revival gets bought. Off by default (dynamic_budget
    # =False reduces to the static rule exactly) so every existing arm's
    # results are unaffected unless explicitly opted in.
    dynamic_budget: bool = False
    kv_low: float = 0.30                  # occupancy below this: full budget_depth
    kv_high: float = 0.80                 # occupancy at/above this: depth_min_scale * budget_depth
    # depth_min_scale=0.5 (with budget_depth=4, speculative_num_steps=8) let
    # the average row survive only 2 of 8 draft steps under KV pressure --
    # short of even the depth-2 tau checkpoint, let alone depth-4. Measured
    # -10.6% to -15.8% throughput/MAT vs echo_full at n=128 (see
    # scripts/diag_priced_v2_dynamic_budget.py), not a smaller edge but a
    # severe regression. 0.75 keeps the floor at budget_depth=3 (of 8) --
    # still above the depth-2 checkpoint even at maximum KV pressure.
    depth_min_scale: float = 0.75         # floor on the scale-down, applied at kv_high and beyond

    # `entropy_v1`: length-normalized, entropy-penalized path score +
    # relative (tau_ratio) pruning, in place of echo/priced's raw
    # cumulative-confidence + absolute-tau rule. See select()'s entropy_v1
    # branch for the full rationale and the top-k-restricted-entropy caveat.
    entropy_lambda: float = 0.20          # weight on the entropy penalty term
    tau_ratio: float = 0.10               # keep v iff P(v) >= tau_ratio * max_u P(u), evaluated per-step
    # `entropy_v2`: absolute floor on the entropy-penalized score itself,
    # replacing entropy_v1's tau_ratio (measured inert at n=128 -- pass_rate
    # 1.000 at every depth, see mvss_ext/README.md's entropy_v2 section).
    # -1.0 (the initial calibration-derived guess, from a coarse bin-
    # quantile read of results/feature_log_uniform.jsonl) was TOO
    # AGGRESSIVE: swept -1.0/-1.5/-2.0/-2.5/-3.0 at n=64/rate=8
    # (scripts/diag_entropy_v2_floor_sweep.py, NPASS=5 medians) --
    # -1.0 measured -2.40% throughput / -2.03% MAT vs echo_full (real-time
    # score uses cumulative confidence + running entropy sum, not the
    # per-request aggregate the calibration data measured, so the initial
    # guess didn't transfer directly). -1.5 is the clear winner of the
    # grid: -0.03%/+0.84%, the only point with both metrics favorable
    # (-2.0: -1.86%/+0.86%; -2.5: -0.87%/+0.19%; -3.0: -0.67%/-0.10%, i.e.
    # going more permissive past -1.5 does NOT keep helping -- MAT gains
    # plateau while throughput cost re-grows). -1.5 is the new default.
    entropy_score_floor: float = -1.5

    # `entropy_v3`: acts at GENERATION time, not row-survival time (unlike
    # v1/v2, which only ever filter already-generated rows post-hoc). Before
    # each depth's select_top_k_tokens call, a row whose entropy on ITS OWN
    # freshly-sampled topk_p was already low (confident, single dominant
    # candidate) has its non-top1 candidate columns suppressed -- pushed
    # toward zero probability so the model's own global top-k re-selection
    # naturally starves that row's redundant branches and gives the
    # reclaimed width to rows that were actually uncertain. Does not touch
    # select_top_k_tokens or introduce ragged per-row topk (that would need
    # ragged tensors -- true dynamic branching-factor-per-row, out of scope
    # here, same category of rewrite as the original A* proposal).
    entropy_v3_h_threshold: float = 0.5   # row entropy below this: suppress non-top1 columns
    entropy_v3_suppress_scale: float = 0.01  # multiply suppressed columns' probability by this (not exactly 0: avoids NaN in downstream renorm/log)

    # `entropy_v4`: per-STEP (non-cumulative) floor on step_top1, i.e. cut a
    # branch the instant its CURRENT depth's top-1 candidate probability
    # drops below this, instead of v2's cumulative entropy-penalized score
    # floor. Motivated by a proposal to terminate branches on local signal
    # collapse rather than waiting for the cumulative product to decay --
    # scoped down here to "which already-computed per-step signal is the
    # keep/cut rule", no new training or intra-forward-pass hook (that part
    # of the original proposal needs a trained mid-layer probe + ragged
    # batching inside one draft step, out of scope, same class of rewrite as
    # the original A* proposal and entropy_v3's width narrowing). Floor
    # calibrated from results/feature_log_uniform.jsonl: pmax_min bucketed
    # against accept_len is a clean monotonic gradient (no cliff) --
    # [0.1,0.2)->2.87, [0.2,0.3)->3.23, [0.3,0.4)->3.66, [0.4,0.6)->3.97,
    # [0.6,1.0)->4.40 mean accept_len -- and pmax_mean r=+0.449 vs
    # accept_len is the single strongest per-request feature measured
    # (stronger than h_mean's -0.479... wait, h_mean is larger in
    # magnitude -- see entropy_v2's calibration note; pmax was chosen here
    # specifically because it's the STEP-LOCAL analog step_top1 already
    # computes, not because it edges out h_mean on correlation strength).
    # 0.15 sits just below the [0.1,0.2) bucket's lower edge -- deliberately
    # conservative on a first pass rather than cutting into the bucket that
    # still averages 2.87 accepted tokens.
    entropy_v4_pmax_floor: float = 0.15

    # `entropy_v5`: PER-REQUEST adaptive tau. echo_full/entropy_v3 apply one
    # global tau[depth] schedule to every row in the batch regardless of how
    # hard that particular request looks. entropy_v5 keeps the same tau
    # schedule and row-survival mechanism, but scales tau per row by a
    # multiplier derived from THAT row's own depth-0 entropy (captured once,
    # before any gating narrows the batch, then held fixed for the rest of
    # the request -- see _row0_tau_mult in the worker). Low depth-0 entropy
    # (confident/easy from the start) -> multiplier < 1 (more permissive,
    # lower effective tau, request gets to keep exploring longer). High
    # depth-0 entropy (hard from the start) -> multiplier > 1 (stricter,
    # cut sooner, don't spend shared budget on a request that already looks
    # difficult). Bounded to [v5_mult_min, v5_mult_max] so a pathological
    # entropy value can't zero out or explode tau. v5_h_ref is the entropy
    # value that maps to multiplier 1.0 (no adjustment) -- calibrated to
    # roughly the median depth-0 H_mean bucket center from
    # results/feature_log_uniform.jsonl.
    entropy_v5_h_ref: float = 1.372  # median h_mean, results/feature_log_uniform.jsonl (p50=1.372, n=14738)
    entropy_v5_mult_min: float = 0.5
    entropy_v5_mult_max: float = 2.0
    entropy_v5_sensitivity: float = 0.5  # how strongly multiplier reacts to (H - h_ref)

    # `entropy_v6`: BATCH-COMPOSITION-aware budget_depth. Different signal
    # from dynamic_budget (TESTED AND REJECTED -- that scaled on KV
    # occupancy, a resource-pressure signal, and made things worse). v6
    # instead scales budget_depth on the ACTIVE BATCH's mean depth-0 entropy
    # -- a request-difficulty signal, not a resource one. A mostly-confident
    # batch (low mean H) can afford to go deeper (higher budget_depth,
    # spend the shared pool on depth for rows likely to keep paying off); a
    # mostly-uncertain batch (high mean H) is better served spending the
    # pool on width instead (lower budget_depth, more rows get a shot at
    # shallow depth rather than a few rows getting deep on shaky ground).
    # Read once per draft_forward call from the batch's own topk_p BEFORE
    # any gating narrows it (same call site as _kv_occupancy), so it's a
    # snapshot of batch composition at the start of this call, not updated
    # mid-call.
    # entropy_v6_h_ref is MODEL-SPECIFIC -- draft models have real, different
    # baseline entropy distributions, confirmed by direct measurement, not
    # assumption. Default here (1.372) is Qwen3-8B's real measured median
    # h_mean (results/feature_log_uniform.jsonl, n=14738 uniform-mode rows).
    # DeepSeek-R1-Distill-Llama-8B's real measured median is 1.737
    # (results/feature_log_deepseek_calibration.json, n=13316 uniform-mode
    # rows via scripts/calibrate_h_ref.py) -- notably higher, meaning
    # DeepSeek's draft distributions are systematically more uncertain on
    # average. Reusing Qwen3's h_ref=1.372 on DeepSeek made nearly every
    # batch look "above reference" to the gate, biasing it toward the
    # shallow/width-favoring branch far more than intended -- this is the
    # root cause of entropy_v6 measuring flat-to-negative on DeepSeek at
    # n=32 (mat -0.31% to +0.27% vs Qwen3's consistent +2% to +6%) before
    # this was caught. Diag scripts targeting a non-Qwen3 model MUST pass
    # their own measured h_ref via the control file, not rely on this
    # default -- see scripts/diag_entropy_v6_deepseek.py.
    entropy_v6_h_ref: float = 1.372
    entropy_v6_depth_min_scale: float = 0.6
    entropy_v6_depth_max_scale: float = 1.5
    entropy_v6_sensitivity: float = 0.5
    # See effective_budget_depth()'s docstring: flips the sign of the
    # h_mean-vs-h_ref delta. Default False reproduces the original
    # (empirically backwards, per the 15-bin Llama-3.1 measurement)
    # direction unchanged for every existing script/result.
    entropy_v6_reversed: bool = False
    # entropy_v8: DISCRETE threshold-based depth selection, not a continuous
    # scale -- explicit user request after the linear entropy_v6 formula
    # (both directions tried, see entropy_v6_reversed) showed no clean fit
    # to the real 15-bin winner data on either MAT or throughput (best fit
    # 10/15 bins within 1 step; correlation(h_mean, bd9-bd7 advantage) was
    # weak in BOTH metrics, r=-0.197 MAT / r=-0.253 throughput -- neither
    # supports a monotonic relationship). This mode instead directly picks
    # one of three USER-SPECIFIED static depths by which tercile of the
    # measured h_mean range the active batch falls into: batch_h_mean <
    # entropy_v8_low_cut -> entropy_v8_bd_low; entropy_v8_low_cut <= h <
    # entropy_v8_high_cut -> entropy_v8_bd_mid; h >= entropy_v8_high_cut ->
    # entropy_v8_bd_high. Defaults (cuts at the real 15-bin tercile
    # boundaries 1.428/1.607, low=9/mid=8/high=7) encode the DIRECTION the
    # user asked to test -- low entropy gets the DEEPEST budget, high
    # entropy the SHALLOWEST -- opposite to entropy_v6's original
    # low-entropy-deeper assumption; the 15-bin data didn't clearly support
    # either direction, so this is a hypothesis to test, not a fit.
    entropy_v8_low_cut: float = 1.428
    entropy_v8_high_cut: float = 1.607
    entropy_v8_bd_low: float = 9.0
    entropy_v8_bd_mid: float = 8.0
    entropy_v8_bd_high: float = 7.0

    # entropy_v10: a real "lightweight classifier" instead of entropy_v8's
    # hand-picked tercile cuts -- a single-split (depth-1) decision tree,
    # FIT (not guessed) by exhaustive threshold search over the 45-entropy-
    # bin measurement (results/entropy_v8_v9_vs_static_by_bin45_util.json,
    # n=16, rate=0, Llama-3.1-8B), maximizing mean MAT of the resulting two
    # leaves. A depth-2 tree (3 leaves, thresholds 1.586/1.707) was also fit
    # and scored only marginally better in-sample (avg MAT 4.2473 vs
    # 4.2456) while its 3rd leaf covers just 7 of 45 bins -- too little
    # support to trust over the 1-split tree's cleaner generalization, so
    # 1-split was kept. Cross-validated leave-one-bin-out: avg MAT on the
    # held-out bin = 4.2402, close to the in-sample 4.2456, confirming this
    # is a real fit and not overfitting to per-bin noise (unlike entropy_v6's
    # continuous formula, which fit theory but lost live). For comparison:
    # const bd7=4.1483, bd8=4.2208, bd9=4.2318 (best static), entropy_v10
    # (this mode)=4.2456, oracle (perfect per-bin choice, unreachable)=4.2897.
    # The single learned split (1.586) is notably close to entropy_v8's
    # high_cut (1.607) but collapses the low/mid terciles into one bd9
    # region -- the data doesn't support a separate bd8 middle band once fit
    # honestly rather than assumed. entropy_v10 uses echo_full's plain
    # row-survival rule, same relationship entropy_v8 has to echo_full.
    entropy_v10_split: float = 1.5862
    entropy_v10_bd_low: float = 9.0   # batch_h_mean < entropy_v10_split
    entropy_v10_bd_high: float = 7.0  # batch_h_mean >= entropy_v10_split

    # `entropy_gate`: superset of entropy_v6 -- SAME continuous
    # batch_h_mean-scaled budget_depth (effective_budget_depth's
    # entropy_v6/v7 branch handles entropy_gate too, unmodified, per
    # explicit user instruction that entropy_gate differ from entropy_v6 by
    # exactly one branch) PLUS a hard BYPASS above entropy_gate_h_cutoff:
    # skip speculative decoding entirely for that decode step (single
    # normal-decode step via the existing SGLang static-bypass mechanism,
    # NOT budget_depth=0 -- see forward_batch_generation's entropy_gate
    # branch for why: the spec tree/verify machinery assumes at least one
    # draft token and errors on an empty tree).
    #
    # entropy_gate_h_cutoff is a BREAK-EVEN point (the h where spec's
    # throughput drops below a no-spec baseline's), a fundamentally
    # different question from entropy_v6_h_ref (a centring/median
    # constant) -- the two must NOT be conflated.
    #
    # CORRECTED VALUE. The first calibration attempt (scripts/
    # calibrate_entropy_gate_cutoff.py) compared speculative_num_steps=8
    # against SGLang's INTERNAL speculative_num_steps=0 + speculative_num_
    # draft_tokens=1 static bypass path -- that path still routes through
    # most of the speculative machinery's per-step bookkeeping (~27ms/step
    # measured), so it drastically understated the real cost gap and
    # produced a wrong h_cutoff=1.8222 (only 9% of steps above it, oracle
    # ceiling <1%). The REAL comparison is against a genuine standalone
    # no-spec server (launch_server_llama31_nospec.sh -- no
    # --speculative-algorithm, no draft model loaded at all), independently
    # measured at 690.21 tok/s median (scripts/measure_nospec_throughput_n16.py,
    # n=16, same 45-entropy-bin prompt pool, 8 passes, verified stable
    # 683-693 tok/s range). Cross-referencing that REAL baseline against
    # the existing 45-bin echo_full(bd7/8/9) throughput sweep (results/
    # entropy_v8_v9_vs_static_by_bin45_util.json) shows spec's best static
    # depth already loses to plain no-spec decoding in 32/45 bins (71%),
    # crossing over at h~=1.348 -- close to entropy_v6_h_ref=1.372 (the
    # pooled median), NOT far above it as the first (wrong) calibration
    # suggested. Oracle ceiling (always pick the better of spec-or-nospec
    # per bin) is ~29.6% throughput -- a fundamentally more promising
    # result than the first calibration's <1% found, and the reason this
    # feature is worth pursuing at all. 1.35 (rounded from the measured
    # 1.348 crossover, leaving headroom before the steep throughput drop
    # that starts just past it) is the corrected default. Still
    # MODEL/WORKLOAD-SPECIFIC: recalibrate against the REAL no-spec server
    # for any other model, topk, num_draft_tokens, or batch size regime --
    # and see entropy_gate_bypass_enabled's docstring for why the bypass
    # mechanism itself (routing through SGLang's internal trivial-verify
    # path, not real no-spec decoding) still can't safely realize this
    # ceiling yet even with the corrected threshold.
    entropy_gate_h_cutoff: float = 1.35
    # `entropy_gate_v3` ONLY -- deliberately a SEPARATE field from
    # entropy_gate_h_cutoff above, not a re-tune of it. The shared field
    # thresholds a batch MEAN (entropy_gate) and is already calibrated and
    # measured at 1.35 for both entropy_gate and entropy_gate_v2; v3
    # thresholds PER-ROW entropy, and the two distributions are different
    # enough that one number cannot serve both without silently
    # re-calibrating the two modes that already depend on it.
    #
    # HOW DIFFERENT, MEASURED (results/per_row_entropy_histogram.json --
    # 6033 real per-row depth-0 readings over 473 logged decode steps,
    # n=16 mixed HumanEval/open-ended batches, Llama-3.1-8B + EAGLE3,
    # collected via the new STEP_TIME_LOG `row_h_values` field):
    #
    #                        per-ROW      per-step batch MEAN   bins45
    #     mean                1.509            1.531            1.494
    #     median              1.739            1.527            1.491
    #     std                 0.567            0.215            0.183
    #     p10                 0.529            1.307            1.271
    #     p50                 1.739            1.527            1.491
    #     p90                 2.001            1.793            1.727
    #     p99                 2.061            1.950            1.792
    #     max                 2.073            1.996            1.809
    #
    # The per-row std is 3.1x the batch-mean std (0.567 vs 0.183): averaging
    # 16 rows collapses the spread, exactly as the CLT says it must. The
    # per-row distribution is also LEFT-skewed against a hard ceiling --
    # ln(topk=8) = 2.079, and the observed max is 2.073, i.e. real rows
    # routinely sit at the maximum-entropy point where the drafter's top-8
    # is a flat distribution. Its median (1.739) is a quarter-nat ABOVE the
    # batch-mean median (1.527), because the mean is dragged down by the
    # long low-entropy left tail (p10 = 0.529) that no batch mean ever
    # reaches.
    #
    # 1.35 sits at p27 of the per-row distribution -- so v3 at the shared
    # cutoff DEMOTES 73% of rows, which is the direct cause of the MAT
    # collapse to ~1.15 recorded in entropy_gate_v3's block comment below.
    # Note the percentile of 1.35 is NOT wildly different across the three
    # (p27 per-row vs p24 in bins45): the calibration error is not "1.35 is
    # at the wrong percentile", it is that the per-row distribution's SHAPE
    # puts most of its mass in a narrow high band just under the ln(8)
    # ceiling, so any cutoff below ~1.9 demotes the majority of rows.
    #
    # Default 1.958 = the measured per-row p80, i.e. a 20% demotion rate --
    # the "a few hard rows decode cheaply while most keep speculating"
    # regime v3 was designed for, instead of 1.35's "nearly everything is
    # demoted". See entropy_gate_v3's block comment for what actually
    # happened when this corrected operating point was swept.
    entropy_gate_v3_h_cutoff: float = 1.958
    # SAFETY DEFAULT -- KEEP FALSE. The live per-step bypass is BLOCKED by a
    # confirmed, precisely-diagnosed but UNFIXED SGLang bug: a trivial-
    # verify call (_build_trivial_verify_input, draft_token_num=1) that
    # follows one or more REAL draft()/verify cycles for the same request
    # crashes with an illegal CUDA memory access inside the TARGET model's
    # own extend-attention Triton kernel (forward_extend ->
    # extend_attention_fwd's _fwd_kernel, sglang/kernels/ops/attention/
    # extend_attention.py) -- confirmed via CUDA_LAUNCH_BLOCKING=1 that this
    # is the true fault site (an earlier trace pointing at
    # fill_bonus_tokens_func was just where the ASYNC error surfaced, not
    # where it occurred). Root cause is narrowed to a buffer/layout mismatch
    # in custom_mask/positions/seq_lens_sum (_build_trivial_verify_input's
    # manual construction, since cuda_graph_custom_mask is None with
    # --disable-cuda-graph) that only manifests when the KV cache's actual
    # occupied length reflects PRIOR REAL spec steps' variable accept_lens
    # -- the STATIC speculative_num_steps==0 config (proven working this
    # session, see launch_server_llama31_spec0.sh + this file's other two
    # bugfixes) never hits this because EVERY step there is a trivial
    # verify, so KV growth is always a predictable +1 and the mismatch
    # never has a chance to appear. Pinning down the EXACT buffer requires
    # reading extend_attention_fwd's Triton kernel indexing math against
    # req_to_token_pool's real slot layout -- deliberately not attempted
    # further this session (open-ended, no guaranteed small fix).
    #
    # Until that upstream gap is fixed, should_bypass_speculation() ALWAYS
    # returns False regardless of entropy_gate_h_cutoff unless this flag is
    # explicitly set True -- entropy_gate then behaves as a pure superset of
    # entropy_v6 (identical continuous depth scaling, zero bypass), which IS
    # fully correct and crash-free (verified: real draft()/verify() cycles
    # under entropy_gate mode work fine end-to-end, see this file's git
    # history). Flip to True only after the attention-kernel bug above is
    # actually fixed and re-verified with the same live-toggle smoke test
    # that caught this (switch modes mid-request at n=16, watch for the
    # illegal-memory-access above).
    #
    # WORTH FIXING: entropy_gate_h_cutoff's corrected calibration (see that
    # field's docstring) found the real oracle ceiling is ~29.6% throughput
    # -- not the <1% the first (wrong) calibration found -- because a
    # trivial-verify call through SGLang's internal machinery is NOT a good
    # stand-in for real no-spec decoding's cost; it still pays most of the
    # spec bookkeeping overhead. This means the crash above blocks a
    # potentially large, real win, not a marginal one -- likely worth the
    # kernel-level debugging this session deliberately stopped short of, OR
    # a redesign that reaches real no-spec-level cost on a bypassed step
    # instead of reusing the internal trivial-verify path at all.
    entropy_gate_bypass_enabled: bool = False
    # Strategy A (default, per explicit user instruction to implement this
    # first): on a bypassed step, still run the draft-extend forward pass
    # to absorb the target's hidden state and keep the draft model's KV
    # cache warm/non-stale. Measured cost: a real, structural ~33-38%
    # throughput overhead vs genuine no-spec decoding even on fully-
    # bypassed high-entropy steps (results/entropy_gate_vs_echo_full_by_bin.json
    # vs results/nospec_throughput_by_bin.json) -- entirely explained by
    # this one extra forward pass. Strategy A is still fully correct and
    # is the verified, shipped default (avg +6.19% throughput / +10.5% e2e
    # vs echo_full across all 45 entropy bins).
    #
    # Strategy B (entropy_gate_warm_drafter_on_bypass=False) skips that
    # forward pass. IMPLEMENTED; went through three follow-up fixes
    # beyond the simple skip before landing on the current design:
    #   1. Skipping via SGLang's own _stub_skipped_draft_extend (used by
    #      the static steps==0 config) ZEROES topk_p -- correct there
    #      (that path never returns to spec) but a real bug for
    #      entropy_gate: a zeroed topk_p normalizes to a UNIFORM
    #      distribution, i.e. MAXIMUM possible entropy, which always reads
    #      as "should bypass" and caused a permanent lock-in (confirmed:
    #      stuck at MAT~1.0 even at the lowest-entropy bin measured).
    #      Fixed with an entropy_gate-specific stub
    #      (_entropy_gate_stub_skipped_draft_extend) that CACHES and
    #      RESTORES the last real topk_p instead of zeroing.
    #   2. Restoring a merely-stale (not corrupted) reading still froze
    #      the gate at whatever entropy triggered bypass entry, forever --
    #      the draft model's own entropy signal necessarily stops updating
    #      once its forward pass is skipped, so caching alone cannot give
    #      a FRESH per-step reading. Tried sourcing entropy instead from
    #      the TARGET model's own next_token_logits (already computed
    #      every bypassed step for the trivial verify, at zero extra
    #      forward-pass cost) -- but a rigorously measured Pearson
    #      correlation against mean_accept_len showed this target-vocab
    #      signal is simply the WRONG PROXY (r=-0.243) compared to the
    #      draft model's own top-k entropy (r=-0.854, on the same real
    #      SPEC steps) -- no amount of cutoff/dwell/smoothing tuning on
    #      top of a fundamentally weak signal could fix it (all tried;
    #      see git history for the abandoned should_bypass_speculation_
    #      vocab/entropy_gate_vocab_h_cutoff mechanism).
    #   3. Fixed properly by making _step_h_mean itself periodically
    #      FRESH and REAL instead of switching signal source: every
    #      entropy_gate_probe_interval-th bypassed step runs the actual
    #      draft-model forward pass (see that field's docstring), so
    #      should_bypass_speculation's existing draft-based check can be
    #      used uniformly for entry AND return-to-spec decisions.
    entropy_gate_warm_drafter_on_bypass: bool = True
    # Strategy B only: run the REAL draft-model forward pass (instead of
    # the cache-restore stub) on every Nth bypassed step, so the draft's
    # own top-k entropy -- proven strongly correlated with mean_accept_len
    # (r=-0.854, see entropy_gate_warm_drafter_on_bypass's docstring) --
    # gets refreshed periodically instead of never (which froze the gate)
    # or always (Strategy A's ~33-38% overhead). A probe step pays the
    # same forward-pass cost as Strategy A for just that one step; between
    # probes, the cache-restore stub holds the last probe's real reading.
    # 0 disables periodic probing (pure Strategy B, known to freeze).
    entropy_gate_probe_interval: int = 4
    # Hysteresis for Strategy B (entropy_gate_warm_drafter_on_bypass=
    # False) ONLY: without it, the gate flaps SPEC<->BYPASS on nearly
    # every decode step at high entropy -- confirmed empirically
    # (results/entropy_gate_strategyB_by_bin.log's bin 44: throughput
    # WORSE than echo_full's own collapse, because each flap pays a real
    # apply_runtime_state switch cost on top of wasted setup). Mechanism:
    # returning to spec after a single bypass step immediately reads a
    # high draft-based _step_h_mean again (the batch's real difficulty
    # hasn't changed after one 1-token step), so it re-bypasses next step,
    # oscillating forever. Also needed under the periodic-probe design
    # (see entropy_gate_probe_interval) since _step_h_mean is only
    # refreshed on probe steps and is necessarily stale between them --
    # dwell keeps a streak alive across at least one full probe interval
    # before its (possibly stale) reading is trusted for a return
    # decision. Once a streak begins, it must run at least this many
    # steps before should_bypass_speculation is even consulted again for
    # a return-to-spec decision -- below that count, the streak continues
    # unconditionally. Default 0 (disabled) preserves exact prior
    # behavior for Strategy A, which never reaches this code path at all;
    # Strategy B needs an explicit non-zero value (e.g. 4, matching
    # entropy_gate_probe_interval) to avoid the flapping regression above.
    # Only damps how quickly a streak can END, not how it starts -- the
    # FIRST entry into a bypass streak (draft-based _step_h_mean check) is
    # unaffected by this knob.
    #
    # This is the LOW-entropy dwell value used by effective_dwell_steps()
    # below the entropy_gate_dwell_h_threshold split -- see that method's
    # docstring for why a single flat dwell can't work across the whole
    # entropy range: a 5-bin sweep (h=1.047 to 1.809, probe_interval=4)
    # measured dwell=0 winning decisively at low/mid entropy (949/744/655
    # tok/s vs dwell=4's 636/515/542) but LOSING at high entropy (bin
    # h=1.643: 431 vs 529 tok/s) -- and dwell=2 (an attempted middle
    # ground) was uniformly WORST everywhere (322-552 tok/s), since it's
    # too short to survive one probe_interval cycle but too long to be
    # free, guaranteeing a wasted mid-cycle commit on every streak.
    entropy_gate_bypass_dwell_steps: int = 0
    # HIGH-entropy dwell value for effective_dwell_steps() -- see
    # entropy_gate_bypass_dwell_steps's docstring for the measured
    # low-vs-high crossover. Applied when batch_h_mean is at or above
    # entropy_gate_dwell_h_threshold.
    entropy_gate_bypass_dwell_steps_high: int = 4
    # Crossover point between entropy_gate_bypass_dwell_steps (below) and
    # entropy_gate_bypass_dwell_steps_high (at/above). Calibrated from a
    # 5-bin sweep with samples at h=1.047, 1.358, 1.491, 1.643, 1.809:
    # dwell=0 still won at h=1.491, dwell=4 won at h=1.643 -- the
    # crossover lies somewhere in between. Set closer to 1.643 than to
    # 1.491 since the h=1.643 win for dwell=4 was a clear ~18% margin
    # while h=1.491's dwell=0 win was a clear majority of the range
    # sampled so far; NOT precision-calibrated to the same rigor as
    # entropy_gate_h_cutoff (only 5 bins sampled here, vs h_cutoff's full
    # 45-bin real-no-spec comparison) -- a reasonable interim value
    # pending a finer sweep if this boundary turns out to matter more
    # than the coarse split already captures.
    entropy_gate_dwell_h_threshold: float = 1.55

    # `entropy_gate_v2`: the SAME entropy cutoff as entropy_gate, applied
    # PER ROW instead of to the batch MEAN. entropy_gate's decision
    # granularity is the whole decode step: one scalar (_step_h_mean) picks
    # SPEC-or-BYPASS for every row at once. That is a real information loss,
    # and a measurable one -- draft_forward already computes _row_h (the
    # per-row top-k entropy _step_h_mean is the .mean() of) and FEATURE_LOG
    # captured its spread as batch_h_std precisely because h_mean-only
    # splits were suspected of hiding within-batch heterogeneity (see
    # entropy_v10's docstring: "the data doesn't support a separate bd8
    # middle band once fit honestly"). A mixed batch -- a few easy
    # boilerplate rows at h~0.6 alongside a few genuinely uncertain rows at
    # h~2.0 -- averages to something near the cutoff and gets ONE verdict
    # that is wrong for both halves: bypass throws away the easy rows'
    # cheap, high-accept-length speculation, spec pays full draft+verify
    # cost on rows that will accept ~1 token.
    #
    # entropy_gate_v2 instead EXCLUDES the above-cutoff rows from the step
    # entirely and runs a normal, real draft()+verify() on the rest. An
    # excluded row is NOT given a trivial 1-node bypass verify (which is
    # what entropy_gate does batch-wide, and what the confirmed-unfixed
    # extend_attention_fwd illegal-memory-access above blocks): it simply
    # does not participate in this forward at all, exactly like a
    # continuous-batching row that wasn't scheduled this iteration. That is
    # the design's main structural advantage over entropy_gate -- it never
    # constructs a draft_token_num=1 verify following real spec steps, so
    # it never reaches the crashing kernel path, and correspondingly
    # entropy_gate_bypass_enabled's safety default does not have to hold it
    # back the same way (the flag is still honored, see
    # should_exclude_row_from_speculation, so v2 stays opt-in and the
    # default remains a plain no-op reuse of echo_full's row survival).
    #
    # The cost this trades against: an excluded row makes NO forward
    # progress this step -- it emits zero tokens, its seq_len is unchanged,
    # and it waits for a step where its own entropy has fallen back below
    # the cutoff. That is only a win if the rows that DO run get enough
    # extra tree budget out of the smaller batch to more than cover the
    # excluded rows' idled steps. Budget-wise that transfer is automatic
    # and needs no new scaling knob: the worker computes its row-step pool
    # as _budget_max = round(_orig_bs * effective_budget_depth(...)) where
    # _orig_bs is the batch size draft_forward actually sees -- i.e. the
    # ALREADY-FILTERED size -- so filtering M rows down to N before calling
    # draft() hands those N rows a pool of N*budget_depth. Each surviving
    # row keeps the full per-row budget_depth it would have had; the pool
    # shrinks in proportion to the rows removed rather than being
    # redistributed. (Confirmed by reading draft_forward's own K_max
    # computation, not assumed -- nothing downstream of the filter
    # references the pre-filter batch size.)
    #
    # MEASURED RESULT (first implementation, n=16 mixed-difficulty batch --
    # alternating HumanEval code prompts and open-ended prose prompts, so
    # each step's batch is genuinely heterogeneous; max_new_tokens=64,
    # temperature=0, Llama-3.1-8B + EAGLE3, results/smoke_entropy_gate_v2.json
    # and results/entropy_gate_v2_cutoff_sweep.json):
    #
    #   entropy_gate (h_cutoff=1.35)  377.5 tok/s
    #   echo_full bd8                 314.1 tok/s
    #   entropy_gate_v2 h=1.35         51.6 tok/s   (-86% vs entropy_gate)
    #   entropy_gate_v2 h=1.55         51.5 tok/s
    #   entropy_gate_v2 h=1.75         52.2 tok/s
    #   entropy_gate_v2 h=1.95         58.3 tok/s
    #   entropy_gate_v2 h=2.10        270.4 tok/s
    #
    # CORRECTNESS IS NOT THE PROBLEM: every arm produced 0 coherence
    # problems and 16/16 byte-identical responses across repeated
    # temperature=0 runs, i.e. the filter + re-expansion assign the right
    # tokens to the right requests and track KV/positions exactly (a
    # misassignment shows up as garbled text or as temp-0 non-determinism,
    # and neither appeared at any cutoff).
    #
    # THE POLICY IS. entropy_gate_h_cutoff was calibrated against a
    # mechanism where an above-cutoff step still MAKES PROGRESS -- the
    # trivial-verify bypass decodes exactly one token, so the comparison
    # it encodes is "one cheap token vs one expensive speculated token."
    # Under v2 an above-cutoff row produces NOTHING, so the same threshold
    # answers a different question, and answers it badly: 34 of the 45
    # measured entropy bins (76%) sit above 1.35
    # (results/entropy_bins_45.json), so ~3 of every 4 row-steps are
    # spent stalling rather than decoding, and the batch inches forward on
    # the entropy_gate_v2_min_kept_rows floor alone. The sweep above is
    # the clean confirmation: throughput is flat and low from 1.35 to
    # 1.95, then jumps to near-echo_full at 2.10 -- exactly the cutoff
    # where the per-row exclusion rate reaches zero and v2 degenerates
    # into plain echo_full. The mode is fastest precisely when its own
    # mechanism is switched off, which is the signature of a mechanism
    # whose costs exceed its benefits at every operating point tested,
    # not of one that needs retuning.
    #
    # (Note the sweep's crossover sits ABOVE where the 45-bin table
    # predicts -- 1.95 still shows 0/45 bins above cutoff yet is still
    # slow. That table bins batch MEANS; v2 gates on per-ROW entropy,
    # whose distribution has a fatter right tail, so individual rows keep
    # crossing a threshold no bin mean reaches. Any future recalibration
    # of a per-row cutoff must be done against a per-row entropy
    # histogram, not this batch-mean one -- reusing the batch-mean
    # calibration is the specific mistake that produced the numbers
    # above.)
    #
    # WHY THIS IS A REAL FINDING AND NOT JUST A BAD DEFAULT: the deficit
    # is structural. An excluded row idles a full decode step, and a
    # decode step's cost is dominated by the target forward that the KEPT
    # rows pay for anyway -- so exclusion saves only the marginal cost of
    # carrying one more row through a batched kernel (near-zero at these
    # batch sizes) while forfeiting that row's entire token of progress.
    # entropy_gate's bypass wins where v2 loses for exactly this reason:
    # it declines to SPECULATE without declining to DECODE. For v2 to pay
    # off, an excluded row's freed budget would have to make the kept rows
    # accept enough extra tokens to cover the forfeited step outright, and
    # at budget_depth=8 the kept rows are not budget-starved enough for
    # that transfer to be worth anything close to a whole step.
    #
    # KEPT anyway, disabled by default (entropy_gate_bypass_enabled=False
    # gates it exactly as it gates entropy_gate), because the negative
    # result is worth having recorded with a working implementation behind
    # it: the per-row exclusion machinery is verified correct, so if a
    # future variant wants to reuse it -- e.g. excluding a row only when
    # it can be given something else to do, or pairing exclusion with a
    # real no-spec decode for the excluded rows so they still advance --
    # the plumbing (filter, budget transfer, re-expansion) is already
    # proven rather than hypothetical.
    entropy_gate_v2_min_kept_rows: int = 1
    # Floor on how far one step may filter the batch down. A step that
    # excluded EVERY row would leave a zero-row ScheduleBatch, and the
    # draft/verify path is not built to run on one: filter_batch itself
    # short-circuits on an empty keep_indices ("Filter out all requests.
    # Stale tensors are left as-is: is_empty() keys off reqs, so callers
    # drop the batch before a forward reads them" -- schedule_batch.py),
    # i.e. it deliberately leaves the tensor fields STALE and full-width,
    # expecting the caller to abandon the batch rather than forward it.
    # Forwarding it anyway would feed mismatched row counts straight into
    # the attention kernels -- the same class of shape/buffer mismatch as
    # the extend_attention_fwd crash documented above, and not worth
    # rediscovering. It would also be a pure throughput loss even if it
    # worked: the whole step's scheduling, KV bookkeeping and Python
    # overhead would be paid to produce zero tokens for zero rows, and the
    # NEXT step reads the same (unchanged, because nothing advanced)
    # entropies and excludes everything again -- a livelock that only ends
    # when an unrelated request joins the batch.
    #
    # When the cutoff would exclude everything, the LOWEST-entropy rows are
    # kept instead (see select_kept_rows_by_entropy) -- "least bad
    # available" rather than an arbitrary prefix, so a high-entropy batch
    # degrades to speculating on its most-promising rows rather than
    # stalling. 1 is the minimum that keeps the invariant; raising it makes
    # the mode more conservative (closer to plain echo_full), and it is
    # deliberately a row COUNT rather than a fraction so the guarantee
    # holds identically at every batch size instead of rounding to zero on
    # small batches.

    # `entropy_gate_v3`: entropy_gate_v2's PER-ROW split, with the one
    # change the v2 measurement identified as the whole problem. v2 and v3
    # compute the SAME per-row entropy, apply the SAME entropy_gate_h_cutoff
    # per row, and produce the SAME kept/excluded partition (v3 literally
    # calls select_kept_rows_by_entropy's logic via
    # select_kept_rows_by_entropy_v3, so the two modes can never diverge on
    # WHICH rows are split -- only on what happens to the excluded ones).
    #
    # WHAT CHANGED, AND WHY IT IS THE ONLY THING THAT NEEDED TO. v2's
    # excluded rows get NOTHING: no draft, no verify, no token, seq_len
    # unchanged. That measured -86% vs entropy_gate (377.5 -> 51.6 tok/s,
    # see entropy_gate_v2_min_kept_rows's docstring for the full sweep) and
    # the diagnosis there is explicit: "an excluded row idles a full decode
    # step, and a decode step's cost is dominated by the target forward that
    # the KEPT rows pay for anyway -- so exclusion saves only the marginal
    # cost of carrying one more row through a batched kernel (near-zero at
    # these batch sizes) while forfeiting that row's entire token of
    # progress. entropy_gate's bypass wins where v2 loses for exactly this
    # reason: it declines to SPECULATE without declining to DECODE."
    #
    # v3 takes that sentence literally. An above-cutoff row is not dropped
    # from the step; it is given the SAME cheap trivial 1-node verify
    # entropy_gate already gives the whole batch when it bypasses
    # (_build_trivial_verify_input + verify, draft_token_num=1) -- one real
    # target forward, one real sampled token, accept_len=1, seq_len += 1.
    # Below-cutoff rows still get the full real draft()+verify() tree. Both
    # halves make REAL progress in the SAME step; the split decides only
    # how much speculation each half is worth, which is the question the
    # per-row entropy actually answers.
    #
    # WHY THE SECOND VERIFY CALL IS AFFORDABLE (the central bet of v3 over
    # v2, checked against existing measurements before implementing rather
    # than assumed). A trivial verify is not a scaled-down tree verify, it
    # is a plain decode: draft_token_num=1, no draft-model forward, no tree
    # construction, one target forward over bs rows. The cost of that path
    # is already measured in this repo -- entropy_gate's whole-batch bypass
    # is built from exactly it, and at high-entropy bins
    # results/entropy_gate_vs_echo_full_by_bin.json puts bypassing
    # entropy_gate within a few percent of results/nospec_throughput_by_bin
    # .json's real no-spec decode (~686 tok/s), i.e. a trivial-verify step
    # costs about what one ordinary decode step costs. So v3 trades:
    #   PAY   one extra target forward over the EXCLUDED rows only
    #         (a fraction of the batch, at plain-decode cost per row), plus
    #         two apply_runtime_state switches of Python-level bookkeeping.
    #   GAIN  one real token for every excluded row, every step -- exactly
    #         the progress v2 forfeited on ~76% of row-steps.
    # A forfeited token costs a whole future decode step to recover; a
    # second cheap dispatch costs a fraction of one. The inequality is not
    # close, which is why v2's deficit was 86% rather than marginal.
    #
    # SEQUENTIAL, NOT CONCURRENT -- and that is forced, not a shortcut.
    # Running the two halves "at the same time" would require two different
    # tree shapes to be live in the worker simultaneously, and
    # apply_runtime_state is genuinely GLOBAL worker mutation, not a
    # per-call-argument scope: it overwrites self.speculative_num_steps,
    # self.speculative_num_draft_tokens, the draft worker's
    # draft_attn_backend / cuda_graph_runner / draft_extend_attn_backend,
    # draft_runner.attn_backend, AND
    # target_worker.model_runner.attn_backend + decode_cuda_graph_runner --
    # all singleton fields on one worker (read directly from
    # eagle_worker_v2.py's apply_runtime_state, which is also why
    # SpecRuntimeState's own docstring calls a switch "swapping the entire
    # state atomically"). There is no representation of "both shapes are
    # live." So v3 runs them one after the other INSIDE one
    # forward_batch_generation call: real tree draft+verify on the kept
    # sub-batch at the normal state, then switch to the cached steps=0/
    # draft_tokens=1 bypass state and trivial-verify the excluded
    # sub-batch, then switch back. Same step, same scheduler iteration,
    # both results merged before returning -- which is the property that
    # matters, since v2's deficit came from deferring progress to a LATER
    # scheduler iteration, not from doing work in a particular order within
    # one.
    #
    # MERGING TWO REAL RESULTS (the new work vs v2). v2 only had to
    # synthesize a fake no-op for excluded rows; v3 has two genuine
    # GenerationBatchResults built at DIFFERENT tree widths -- the kept
    # half's next_token_ids is (N_kept * stride) wide with stride =
    # speculative_num_draft_tokens (64), the excluded half's is
    # (N_excl * 1). They cannot be scattered into one tensor without
    # re-striding the narrow one up to the wide stride first, and
    # accept_lens/new_seq_lens/next_draft_input must interleave by ORIGINAL
    # row index. That merge is what _entropy_gate_v3_merge_outputs does;
    # the row-scatter primitive itself is v2's, reused unchanged.
    #
    # NOTE on the histogram bug v2 had to pre-compensate for: it does NOT
    # recur here. That bug existed because an excluded row's accept_len was
    # 0, making num_correct_drafts = -1 and driving `hist[-1] += 1`. Every
    # v3 row has accept_len >= 1 (a trivial verify always accepts its root
    # and samples a bonus token), so num_correct_drafts >= 0 for every row
    # and the stock guard is never handed a negative index. No
    # pre-compensation is performed, deliberately -- and the v3 rows'
    # histogram entries are then genuinely correct rather than cancelled,
    # since a trivial verify IS a real verify round with 0 correct drafts.
    #
    # Gated by the SAME entropy_gate_bypass_enabled flag as entropy_gate
    # and entropy_gate_v2 (see select_kept_rows_by_entropy_v3), so v3 ships
    # DISABLED BY DEFAULT with no new default required: with the flag off,
    # the split never happens and the mode is a plain no-op reuse of
    # echo_full's row survival, exactly as v2 is.
    #
    # Reuses entropy_gate_v2_min_kept_rows rather than adding a v3 twin:
    # the floor means the same thing in both modes (never let a step filter
    # the batch down past this many rows for the REAL-tree half), and the
    # empty-kept-batch hazard it guards -- filter_batch short-circuiting on
    # empty keep_indices and leaving stale full-width tensors -- is
    # identical because v3 filters with the same call. The one semantic
    # difference is that v3's floor is less load-bearing: under v2 a batch
    # that kept only the floor rows made almost no progress, whereas under
    # v3 the non-kept rows are all still decoding a token each, so hitting
    # the floor degrades v3 to "entropy_gate's bypass, plus a few
    # speculating rows" rather than to a near-stall.
    #
    # MEASURED RESULT (n=16 mixed-difficulty batch -- the SAME alternating
    # HumanEval/open-ended prompts and the SAME max_new_tokens=64,
    # temperature=0, Llama-3.1-8B + EAGLE3 setup v2 was measured on, so the
    # two are directly comparable; results/smoke_entropy_gate_v3.json and
    # results/entropy_gate_v3_cutoff_sweep.json):
    #
    #   entropy_gate (h_cutoff=1.35)  375.0 tok/s   MAT 1.65
    #   echo_full bd8                 317.0 tok/s   MAT 2.62
    #   entropy_gate_v3 h=1.35        223.2 tok/s   MAT 1.15
    #   entropy_gate_v3 h=1.55        223.2 tok/s   MAT 1.15
    #   entropy_gate_v3 h=1.75        222.1 tok/s   MAT 1.23
    #   entropy_gate_v3 h=1.95        212.9 tok/s   MAT 1.41
    #   entropy_gate_v3 h=2.10        272.5 tok/s   MAT 2.20
    #   entropy_gate_v2 h=1.35         51.7 tok/s   (unchanged, re-measured
    #                                                in the same session)
    #
    # THE HYPOTHESIS WAS HALF RIGHT. v3 beats v2 by +332% (51.7 -> 223.2),
    # which is a large, reproducible margin (223.2 / 223.1 across two
    # independent full runs) and confirms the central bet: giving a
    # high-entropy row a cheap real token beats giving it nothing. The
    # structural deficit v2's docstring identified -- "an excluded row
    # idles a full decode step ... while forfeiting that row's entire token
    # of progress" -- is genuinely fixed. Correctness is clean at every
    # cutoff: 0 coherence problems and 16/16 byte-identical responses
    # across repeated temperature=0 runs in all arms.
    #
    # BUT v3 STILL LOSES to plain entropy_gate (-40.5%) and even to
    # echo_full (-30%), and the cutoff sweep says why in the same way v2's
    # did: v3's throughput is FLAT from 1.35 to 1.75, dips at 1.95, then
    # JUMPS to 272.5 at 2.10 -- and an extension probe (h=2.10 vs h=3.00)
    # returns 272.4 vs 272.6 tok/s at an IDENTICAL MAT of 2.196, i.e. the
    # two cutoffs are the same run. That equality is the proof the jump is
    # degeneration, not tuning: past ~2.10 no row is above cutoff, the
    # split never happens, select_kept_rows_by_entropy_v3 returns None, and
    # v3 is executing plain echo_full. Like v2, the mode is fastest exactly
    # where its own mechanism is switched off.
    #
    # WHY, CONCRETELY -- and it is NOT the second verify's dispatch cost.
    # Read the MAT column: at every working cutoff v3's mean accepted
    # tokens collapses to ~1.15, against echo_full's 2.62 and
    # entropy_gate's 1.65. A MAT of 1.15 means almost every row is coming
    # back with a single token, i.e. almost every row is being DEMOTED to
    # the trivial verify. The per-ROW entropy distribution has a much
    # fatter right tail than the batch-MEAN distribution
    # entropy_gate_h_cutoff was calibrated against (v2's docstring already
    # warned of exactly this: "That table bins batch MEANS; v2 gates on
    # per-ROW entropy ... so individual rows keep crossing a threshold no
    # bin mean reaches"), so at h=1.35 the split is not the intended
    # "a few easy rows keep speculating while a few hard ones decode
    # cheaply" -- it is "nearly everything is demoted."
    #
    # And a batch where nearly every row is demoted is strictly WORSE than
    # entropy_gate bypassing that same batch wholesale, because v3 still
    # pays for the full machinery around the split: a real draft() tree for
    # the handful of kept rows, TWO target forwards instead of one, two
    # apply_runtime_state switches, and the filter/merge bookkeeping --
    # all to produce the ~1 token per row that entropy_gate's single
    # whole-batch trivial verify produces in one forward with none of that
    # overhead. That is the entire -40.5%: not the second verify being
    # expensive in isolation (the pre-implementation cost check against
    # results/entropy_gate_vs_echo_full_by_bin.json vs
    # results/nospec_throughput_by_bin.json was right that a trivial verify
    # costs about one plain decode), but the second verify being paid on
    # top of a first verify that is buying almost nothing.
    #
    # WHAT THIS RULES IN AND OUT. It does NOT reproduce v2's finding: v2
    # was slow because stalled rows made no progress, and that specific
    # defect is fixed and measurably worth +332%. What v3 shows instead is
    # a CALIBRATION failure that the mechanism cannot fix on its own -- the
    # inherited batch-mean cutoff demotes far too much when applied per
    # row. The honest next experiment is therefore NOT another mechanism:
    # it is to recalibrate the per-row cutoff against a real PER-ROW
    # entropy histogram (v2's docstring already flagged this as required
    # and it has still never been done -- results/entropy_bins_45.json is a
    # batch-mean table and reusing it is precisely the mistake that
    # produced both v2's and v3's numbers). A per-row cutoff placed so that
    # only a genuine minority of rows is demoted would let v3's split do
    # the thing it was built for; at h=1.35 it never gets the chance. Until
    # that histogram exists, v3's operating point is unknown rather than
    # proven bad, which is a materially different conclusion from v2's
    # (whose deficit was structural and held at every cutoff tested).
    #
    # ---- RESOLVED: the histogram now exists, and v3 IS proven bad. ----
    #
    # results/per_row_entropy_histogram.json (6033 real per-row readings,
    # 473 logged decode steps, collected through the new STEP_TIME_LOG
    # `row_h_values` field) gives the per-row distribution that was missing;
    # entropy_gate_v3_h_cutoff's docstring above has the full table. The
    # short version: per-row p50 = 1.739 against a ln(topk=8) = 2.079
    # ceiling, so 1.35 sits at p27 and demotes 73% of rows -- exactly the
    # "nearly everything is demoted" diagnosis above, now with a number.
    # The usable band is 1.90..2.00 and the PRIOR SWEEP STEPPED OVER IT
    # (1.95 -> 2.10 jumps from 31% demotion to 0%), which is why h=2.10
    # looked like a peak: it is echo_full with the mechanism switched off.
    #
    # Re-swept at cutoffs chosen FROM the measured percentiles, v3 reading
    # its own field, same n=16 mixed batch, best of 3 reps
    # (results/entropy_gate_v3_recal_sweep.json):
    #
    #   echo_full bd8                     328.4 tok/s   MAT 2.616
    #   entropy_gate h=1.35               387.0 tok/s   MAT 1.648
    #   entropy_gate_v3 h=1.35  (73% dem) 224.2 tok/s   MAT 1.153
    #   entropy_gate_v3 h=1.903 (30% dem) 219.4 tok/s   MAT 1.236
    #   entropy_gate_v3 h=1.958 (20% dem) 213.4 tok/s   MAT 1.490
    #   entropy_gate_v3 h=1.986 (15% dem) 206.1 tok/s   MAT 1.655
    #   entropy_gate_v3 h=2.10  ( 0% dem) 278.0 tok/s   MAT 2.196
    #
    # THE RECALIBRATION WORKED AND V3 STILL LOST. Read the MAT column: it
    # now climbs monotonically with the cutoff (1.153 -> 1.236 -> 1.490 ->
    # 1.655) and the realized demotion rates track the predicted
    # percentiles, so the mechanism is doing precisely what it was designed
    # to do. But throughput moves the OTHER way (224.2 -> 219.4 -> 213.4 ->
    # 206.1): v3 is SLOWEST exactly where it is best-calibrated. At h=1.986
    # it matches entropy_gate's MAT (1.655 vs 1.648) while delivering 47%
    # less throughput (206.1 vs 387.0) -- the same tokens per step, at
    # roughly half the speed. That is the cleanest possible isolation of
    # the overhead, and it removes the last confound: the earlier -40.5%
    # was NOT the bad cutoff.
    #
    # STRUCTURAL VERDICT. The cost is the per-step machinery, and it is
    # paid whenever the split happens at all, in proportion to how often it
    # happens -- so it cannot be tuned away, only switched off (which is
    # what h>=2.10 does). Splitting a batch costs two target forwards, two
    # apply_runtime_state switches, and filter/merge bookkeeping, against
    # entropy_gate's ONE forward for the whole batch. Speculation's win
    # comes from amortizing a single forward over several accepted tokens;
    # v3 doubles the forwards to buy a per-row accept-length improvement
    # that at its very best only reaches parity with what entropy_gate
    # already gets from one. There is no cutoff at which that arithmetic
    # closes, and the sweep shows the curve moving away from the crossing,
    # not toward it.
    #
    # This is a FINAL negative result for the per-row-split family on this
    # setup, and it retires the open question v2 and v3 both left behind:
    # per-row entropy IS a real signal (r=-0.48 vs acceptance, and the MAT
    # column here confirms the split sorts rows correctly), but acting on
    # it at per-step granularity costs more than the signal is worth. A
    # future per-row policy has to be free at the step level -- e.g. one
    # forward with a per-row-shaped tree -- not a second forward.
    # Correctness was never the issue and is not the issue now: 0 errors,
    # 0 coherence problems, and 16/16 byte-identical temperature=0 repeats
    # at every new cutoff (results/smoke_v3_recal_determinism.json).
    #
    # Kept, disabled by default, for that reason: the two-real-results
    # merge is verified correct (see the merge helpers in the worker) and
    # is the reusable part -- any future per-row policy that wants to give
    # different rows different amounts of speculation in ONE step now has
    # working, tested plumbing to do it with.

    # `entropy_gate_v4`: entropy_gate's EXACT batch-level gate, with one
    # thing changed -- what "above cutoff" DOES. entropy_gate answers the
    # above-cutoff case with a 1-node trivial verify (draft_token_num=1, no
    # draft-model tree, one target forward, exactly one token). v4 answers
    # it with a SMALL REAL TREE instead: a third
    # speculative_num_steps/speculative_num_draft_tokens shape sitting
    # between the full budget_depth=8 tree and the 1-node bypass.
    #
    # NOT a third STATE on top of the existing two -- a REPLACEMENT of the
    # bypass shape's destination. Confirmed against should_bypass_
    # speculation's docstring and forward_batch_generation's bypass branch
    # before implementing: that branch is exactly
    #   ensure_shape_states(); apply_runtime_state(bypass); trivial_verify()
    # and the mechanism is entirely shape-agnostic -- apply_runtime_state
    # swaps steps/draft_tokens/attention-backends/graph-runners atomically
    # (SpecRuntimeState's own "swapping the entire state atomically") and
    # nothing downstream cares WHICH shape it landed on. So v4 is that same
    # branch with `bypass_state` -> `v4_shrunk_state` and
    # `_build_trivial_verify_input(batch)` -> the normal
    # `self.draft_worker.draft(batch)` call the else-branch already makes.
    # Two shapes, not three; the experiment is "small real tree vs 1-node
    # trivial verify as the above-cutoff behavior", and adding a third
    # state would confound exactly that comparison.
    #
    # WHY THE SHARED entropy_gate_h_cutoff IS THE RIGHT ENTRY THRESHOLD
    # (checked, not assumed). entropy_gate_h_cutoff was calibrated as a
    # BATCH-MEAN break-even against a real standalone no-spec server
    # (crossover h~=1.348 over the 45-bin sweep -- see that field's
    # docstring). v4 gates on the SAME scalar (_step_h_mean) at the SAME
    # granularity (whole batch, one verdict per decode step), so unlike v3
    # -- which moved to a per-ROW distribution with a 3.1x wider std and
    # therefore genuinely needed its own field -- there is no distribution
    # change here to invalidate the calibration. The threshold is directly
    # reusable and 1.35 is the default.
    #
    # The one honest caveat, which is why the override field below exists:
    # 1.35 is the break-even for "speculate at depth 8 vs don't speculate
    # at all". v4's above-cutoff branch is neither of those -- it is
    # "speculate at depth 2-3", whose cost/benefit sits strictly between
    # the two. If a shrunk tree is cheap enough to still pay off where a
    # depth-8 tree does not, the OPTIMAL v4 entry point is HIGHER than 1.35
    # (bypass later, keep speculating longer); if the shrunk tree's fixed
    # per-step overhead dominates its smaller win, it is LOWER. Which way
    # it goes is an empirical question this default cannot answer, so
    # entropy_gate_v4_h_cutoff defaults to the sentinel -1.0 meaning
    # "inherit entropy_gate_h_cutoff" -- v4 ships on the shared, calibrated
    # value exactly as the design asked, and a sweep can probe its own
    # cutoff without perturbing entropy_gate or entropy_gate_v2, both of
    # which read the shared field directly.
    entropy_gate_v4_h_cutoff: float = -1.0
    # Fixed shrunk draft depth for the above-cutoff branch. NOT scaled
    # continuously with entropy-distance-past-the-cutoff: the continuous
    # form is already occupied by effective_budget_depth's entropy_v6
    # branch (which entropy_gate and v4 both inherit unchanged BELOW the
    # cutoff), and stacking a second continuous scale on top of it would
    # make the above-cutoff behavior a function of two interacting
    # entropy-driven scales -- unattributable when measured. A fixed shape
    # keeps the experiment a clean A/B against the 1-node bypass.
    #
    # 2 vs 3, and why 2 is the default. The full shape is steps=8,
    # topk=8, num_draft_tokens=64; the bypass shape is steps=0,
    # draft_tokens=1. A "meaningfully shrunk but still real" tree has to
    # clear two bars: it must be a REAL tree (>=2 steps, so the drafter
    # actually branches and organize_draft_results has a multi-depth
    # candidate pool to compact -- steps=1 degenerates to a flat top-k with
    # no tree structure at all), and it must be cheap enough that its
    # verify is closer to the 1-node bypass's cost than to the full tree's.
    # Verify cost scales with num_draft_tokens (the target forward runs
    # over bs * draft_token_num positions), and the shape's draft-token
    # count is set from the same steps*topk relation the full shape uses
    # (8*8=64) -- so depth 2 -> 16 draft tokens (1/4 of full) and depth 3
    # -> 24 (3/8 of full). 2 is the smaller real tree and the more
    # aggressive test of the hypothesis; both are measured in the sweep
    # rather than one being committed to before the numbers exist.
    #
    # MEASURED RESULT -- V4 WINS, AND BY A LARGE MARGIN. Same n=16 mixed-
    # difficulty batch (alternating HumanEval code / open-ended prose),
    # max_new_tokens=64, temperature=0, Llama-3.1-8B + EAGLE3, best of 3
    # reps, that every v2/v3 number above was taken on -- so these are
    # directly comparable to those tables (results/entropy_gate_v4_sweep
    # .json, and results/entropy_gate_v4_sweep_rep2.json for the repeat):
    #
    #                              run 1        run 2        MAT
    #   echo_full bd8            327.6 tok/s  325.2 tok/s   2.616
    #   entropy_gate h=1.35      386.1 tok/s  385.2 tok/s   1.648
    #   entropy_gate_v4 depth=2  508.0 tok/s  506.1 tok/s   2.299
    #   entropy_gate_v4 depth=3  454.9 tok/s  453.5 tok/s   2.379
    #
    # DEPTH 2 IS THE WINNER and is the default: +31.6% throughput over
    # entropy_gate and +55.1% over echo_full bd8, while carrying a MAT
    # (2.299) far above entropy_gate's (1.648) -- it is faster AND
    # accepting more tokens per step, not trading one for the other.
    # Depth 3 is also a clear win over entropy_gate (+17.9%) with a
    # slightly higher MAT still (2.379), which is the expected ordering: a
    # deeper shrunk tree accepts marginally more per step but costs more
    # verify width (24 vs 16 draft tokens), and at this operating point
    # the extra width is not repaid. That the two depths land in the
    # predicted order, with the predicted MAT/throughput tradeoff between
    # them, is itself evidence the mechanism is doing what it claims
    # rather than measuring an artifact.
    #
    # REPRODUCIBLE, NOT A LUCKY RUN: two independent full sweeps agree to
    # within 0.4% on every arm (508.0/506.1 at depth 2, 454.9/453.5 at
    # depth 3) with MAT identical to three decimals, and the per-rep
    # spread inside each sweep is under 1%. The shape switch is confirmed
    # live in the server log rather than inferred from throughput alone:
    # 38 x "steps 8 -> 2, draft_tokens 64 -> 16" and 44 x "steps 8 -> 3,
    # draft_tokens 64 -> 24", with the matching switch-backs, and a
    # STEP_TIME_LOG run measured 75% of decode steps running at
    # spec_steps=2 against 25% at 8 (h_mean p50=1.515 vs the 1.35 cutoff,
    # 75% of steps above it -- exactly the predicted firing rate).
    # Correctness is clean at both depths: 0 non-200s, 0 coherence
    # problems, and 16/16 byte-identical responses across repeated
    # temperature=0 runs.
    #
    # WHY IT BEATS THE 1-NODE BYPASS, i.e. what v3's structural verdict
    # implies read forward. v3's closing sentence was "a future per-row
    # policy has to be free at the step level -- e.g. one forward with a
    # per-row-shaped tree -- not a second forward." v4 is the batch-level
    # version of that: it changes the SHAPE of the one forward the step
    # was already paying for, and adds nothing. Against that fixed cost,
    # entropy_gate's bypass and v4's shrunk tree buy different amounts:
    # the bypass returns exactly 1 token for its target forward, while a
    # depth-2 tree over 16 draft tokens returns 2.3 on average. Both pay
    # one target forward and one apply_runtime_state switch per
    # transition; only the payload differs. The bypass was never the
    # cheap option -- it was the same-priced option with the smallest
    # possible payload, which is why "speculate less" dominates "don't
    # speculate" here. Note this ALSO explains the MAT column: v4's 2.299
    # sits between echo_full's 2.616 (full tree every step) and
    # entropy_gate's 1.648 (1 token on 75% of steps), exactly where
    # "shrunk tree on the high-entropy 75%" should put it.
    #
    # WHAT THIS DOES NOT ESTABLISH. This is a smoke-level comparison on
    # ONE n=16 mixed batch, not the 45-bin sweep entropy_gate_h_cutoff
    # itself was calibrated on -- the margin is far too large to be noise
    # at this operating point, but the per-bin behavior across the full
    # entropy range is unmeasured, and depth 2 being optimal here does not
    # establish it is optimal at other batch sizes or entropy mixes. The
    # entry cutoff is also still the inherited batch-mean 1.35, which is
    # the break-even for "depth-8 tree vs no spec" and NOT for "depth-8
    # tree vs depth-2 tree" -- see entropy_gate_v4_h_cutoff's docstring.
    # Since a shrunk tree measurably outperforms both neighbors at this h,
    # the v4-optimal cutoff is plausibly LOWER than 1.35 (shrink sooner),
    # and that is the obvious next sweep; the override field exists so it
    # can be run without perturbing entropy_gate or v2.
    entropy_gate_v4_shrunk_depth: int = 2

    # `entropy_gate_v5`: entropy_gate_v4's EXACT degraded state -- the same
    # shrunk real tree, built by the same _entropy_gate_v4_ensure_shrunk_
    # state from the same entropy_gate_v4_shrunk_depth field (v5 does NOT
    # get its own depth knob; sharing the field is what makes this an A/B
    # on the EXIT RULE ALONE) -- with one thing changed: WHEN the mode
    # returns to the full depth-8 tree.
    #
    # THE PROBLEM V5 TARGETS. entropy_gate and v4 both re-ask the entry
    # question on EVERY step: `_step_h_mean > cutoff`. That is a single
    # step's reading of a signal measured to be very noisy -- within one
    # 30-step window of an "easy" run this session, _step_h_mean swung
    # 0.26 to 1.85, i.e. across the 1.35 cutoff repeatedly, on a batch
    # whose actual difficulty was not changing. Using the SAME noisy
    # scalar for both entry and exit means a batch that is genuinely hard
    # can be kicked back to the full tree by one lucky low reading, then
    # kicked back down on the next step. That is not hypothetical here:
    # the earlier Strategy B design in this file (see entropy_gate_bypass_
    # dwell_steps) flapped for exactly this reason, and the dwell counter
    # added to fix it only partially worked -- it could not be tuned to
    # win across the whole entropy range at once (measured: dwell=0 won
    # decisively at low/mid h, dwell=4 won at h=1.643, dwell=2 lost to
    # both), because a step COUNT is a blunt instrument standing in for
    # the evidence the gate actually lacked.
    #
    # THE V5 ANSWER: an ASYMMETRIC gate. Entry stays on entropy (it must
    # -- it is the only signal available BEFORE draft()/verify() run, and
    # it is already calibrated). Exit moves to a DIFFERENT, lagging,
    # ground-truth signal: the realized accept lengths that verify()
    # already returns, averaged over a rolling window. Entropy is a
    # PREDICTION of acceptance; accept_len IS acceptance. While degraded
    # the gate has that ground truth available for free (batch_output.
    # accept_lens, already computed every step and already read by
    # STEP_TIME_LOG's mean_accept_len), so there is no reason to keep
    # steering on the noisy predictor.
    #
    # NOT A REVIVAL OF DWELL. dwell was "stay put for N steps regardless
    # of what you observe". This is "stay put until you have OBSERVED N
    # steps of positive evidence". A dwell counter expires on its own; a
    # window of evidence does not -- a batch that stays hard stays
    # shrunk indefinitely, and one step of good evidence never suffices.
    # The two mechanisms are also on different signals entirely (dwell:
    # raw entropy, this: realized accept length).

    # WHICH ACCEPT-LENGTH STATISTIC -- and why NOT a plain MAT threshold.
    # This is the one genuinely subtle choice in v5 and it was nearly
    # made wrong. The obvious rule is "exit when the windowed mean
    # accept_len exceeds some absolute threshold X". That rule is close
    # to MEANINGLESS in the degraded state, because the degraded state
    # CAPS the very quantity it thresholds: with speculative_num_steps=
    # entropy_gate_v4_shrunk_depth=2 the tree can propose at most 2
    # drafted tokens, so accept_len (which includes the bonus token, same
    # convention as accept_lens everywhere in the worker) can never
    # exceed 3 no matter how easy the batch is. An absolute threshold
    # therefore has almost no room: v4 depth=2 ALREADY measures MAT
    # 2.299 (results/entropy_gate_v4_sweep.json), i.e. 77% of the ceiling,
    # so any threshold high enough to be selective (say 2.5) is asking
    # the shrunk tree to nearly saturate, and any threshold below 2.299
    # fires essentially always. Worse, the quantity is not even the one
    # we want to know about: a HIGH shrunk-tree MAT says "the drafter is
    # right about the 2 tokens it is allowed to propose", which is a
    # statement about ACCEPTANCE RATE, and tells us nothing directly
    # about whether a depth-8 tree would have gotten 6 -- the shrunk tree
    # is structurally incapable of producing the evidence.
    #
    # SO V5 THRESHOLDS SATURATION, NOT MEAN. The signal that DOES carry
    # the information is: what fraction of rows hit the shrunk tree's OWN
    # ceiling? A row at the ceiling accepted every token the tree was
    # able to offer and was cut off by DEPTH, not by a rejection -- that
    # row is direct evidence the batch could have accepted more if given
    # a bigger tree. A row below the ceiling was stopped by a real
    # rejection, and a deeper tree would not have helped it. "Constantly
    # running out of depth" is precisely the observable that means
    # "promote me", and it is exactly what an absolute MAT threshold
    # blurs away. This also makes the rule ROBUST TO THE DEPTH KNOB: it
    # is expressed relative to whatever entropy_gate_v4_shrunk_depth is
    # set to, so it does not silently change meaning when depth 2 is
    # swept against depth 3 (where the ceiling moves 3 -> 4 and any
    # absolute MAT threshold would have to be re-tuned).
    #
    # The window is then a plain mean of that per-step saturation
    # fraction over the last K steps, and exit requires it to sit at or
    # above entropy_gate_v5_exit_saturation for the FULL window -- one
    # lucky step cannot carry it, which is the entire point.
    entropy_gate_v5_exit_window: int = 8
    # WHY K=8. Two bounds, and 8 sits between them. Lower bound: the
    # window must be long enough to average out the entropy-scale noise
    # that motivated v5 -- the measured swing above was over a ~30-step
    # window, so a handful of steps is the minimum that means anything.
    # Upper bound: the window is pure LAG. Every step spent in the window
    # after the batch has actually become easy is a step running a
    # depth-2 tree that should have been running depth 8, and v4's
    # measured firing rate (75% of decode steps above the cutoff) means
    # shrunk stretches are long enough that a large K would leave real
    # throughput on the floor at the end of every hard stretch. 8 steps
    # is roughly 10-25ms of decode at the measured step times -- long
    # enough that a single anomalous step cannot trigger promotion,
    # short enough that the promotion delay is a small fraction of a
    # typical shrunk stretch. NOT swept; a defensible first value, and
    # the honest statement is that K's optimum is unmeasured.
    entropy_gate_v5_exit_saturation: float = 0.75
    # WHY 0.75. This is the fraction of ROW-STEPS in the window that must
    # have hit the shrunk tree's own accept-length ceiling. Anchored to a
    # real measurement rather than picked: v4 depth=2 measured MAT 2.299
    # against a ceiling of 3. If accept lengths were only ever 1 (total
    # rejection) or 3 (full saturation), a mean of 2.299 implies a
    # saturation fraction of about 0.65; real accept lengths also take
    # the middle value 2, which pushes the true saturation fraction
    # BELOW that -- so ~0.65 is an upper bound on what v4's typical
    # above-cutoff traffic already produces. 0.75 is deliberately set
    # ABOVE that routine level: the rule must not fire on an ordinary
    # hard batch (which would make v5 flap exactly like v4 and defeat
    # the design), but must remain reachable on a genuinely easy batch,
    # where nearly every row saturates a 2-deep tree and the fraction
    # approaches 1.0. A value at or below 0.65 would fire continuously;
    # a value near 1.0 would demand perfection and effectively make the
    # degraded state absorbing. UNSWEPT, like K -- both are first
    # principled values, and if v5 underperforms v4 the honest first
    # suspect is that this pair is mistuned rather than that the
    # hysteresis idea is wrong.
    #
    # ================= MEASURED RESULT -- READ THIS WHOLE BLOCK ============
    # v5 IS THE FASTEST ARM EVER MEASURED HERE, AND THE STATED MECHANISM IS
    # NOT WHAT PRODUCED THAT NUMBER. Both halves are true and the second is
    # the more important one. Same n=16 mixed-difficulty batch, MT=64,
    # temperature=0, best of 3 reps, two independent sweeps agreeing within
    # 0.3% on every arm (results/entropy_gate_v5_sweep.json and
    # _rep2.json), directly comparable to v4's table above:
    #
    #                              run 1        run 2        MAT
    #   echo_full bd8            327.4 tok/s  326.7 tok/s   2.616
    #   entropy_gate h=1.35      386.7 tok/s  385.7 tok/s   1.648
    #   entropy_gate_v4 depth=2  507.4 tok/s  507.6 tok/s   2.299
    #   entropy_gate_v5 depth=2  622.4 tok/s  624.0 tok/s   2.069
    #
    # v4 re-measured at 507.4/507.6 against its recorded 506.1/508.0, and
    # entropy_gate and echo_full likewise land on their recorded values --
    # v5 is confirmed purely additive.
    #
    # THE STATE-TRANSITION COUNT, which is what v5 was actually built to
    # improve. STEP_TIME_LOG instrumented both modes with identical
    # counting logic on the same workload:
    #
    #   v4: 40 decode steps,  75% shrunk, 11 transitions (27.5 per 100 steps)
    #   v5: 42 decode steps, 100% shrunk,  0 transitions ( 0.0 per 100 steps)
    #
    # v5 eliminated flapping completely -- and it did so by NEVER LEAVING
    # THE DEGRADED STATE AT ALL. That is not hysteresis. It is a one-way
    # latch, and the throughput win above is the win from "run the depth-2
    # tree unconditionally", not from any smarter exit decision.
    #
    # THE EXIT CONDITION IS UNREACHABLE ON THIS WORKLOAD -- measured, not
    # inferred. Over a 139-decode-step run the windowed saturation fraction
    # was logged every step: min 0.172, mean 0.471, MAX 0.656, against the
    # 0.75 exit threshold. It never came close, so should_exit_shrink_v5
    # never once returned True. My 0.75 derivation above reasoned from v4's
    # MAT 2.299 to an implied saturation of "about 0.65, and really lower",
    # then set the threshold ABOVE that -- and the measured 0.471 mean with
    # a 0.656 ceiling confirms the arithmetic was right while the CONCLUSION
    # drawn from it was backwards: a threshold set above the observed range
    # does not make exit selective, it makes exit impossible.
    #
    # AND LOWERING IT DOES NOT RESCUE THE IDEA. Sweeping the threshold into
    # the reachable range makes exits happen and makes throughput WORSE,
    # monotonically (same batch, window=8):
    #
    #   saturation  tok/s   MAT    shrunk   transitions
    #     0.75      605.5   2.069   100%        0
    #     0.55      606.3   2.069   100%        0
    #     0.40      541.9   2.126    93%        2
    #     0.30      527.3   2.247    85%        6
    #
    # Every step v5 spends back in the full depth-8 tree costs throughput.
    # MAT rises as it returns to the full tree (2.069 -> 2.247, more tokens
    # accepted per step) while tok/s FALLS (606 -> 527) -- the depth-8 tree
    # accepts more per step but not nearly enough to pay for what it costs,
    # at this operating point.
    #
    # VERDICT: THE HYPOTHESIS IS NOT SUPPORTED, AND THE HONEST READING IS
    # THAT V5 IS AN ACCIDENTAL DISCOVERY ABOUT V4'S CUTOFF, NOT A WIN FOR
    # HYSTERESIS. The premise was "v4 flaps on noise, and suppressing the
    # flapping will recover the wasted switch cost". The data says the
    # switches were not the main cost: v4's 11 transitions over 40 steps
    # are real, but v5's entire 115 tok/s advantage is explained by the 25%
    # of steps v4 spends at depth 8 and v5 does not, and the threshold
    # sweep shows throughput tracking THAT fraction directly with
    # transition count along for the ride. A mechanism whose measured
    # benefit survives only while its own decision rule never fires has not
    # demonstrated its decision rule is worth anything.
    #
    # WHAT THIS ACTUALLY FOUND, and it is worth more than v5 is. v4's
    # docstring already predicted this exact result and named the next
    # sweep: "the v4-optimal cutoff is plausibly LOWER than 1.35 (shrink
    # sooner), and that is the obvious next sweep". v5-as-measured IS that
    # sweep's limiting case -- entropy_gate_v4_h_cutoff driven low enough
    # that the shrunk tree runs on essentially every step -- and it wins by
    # 22.7%. The right follow-up is therefore a v4 cutoff sweep (v4 already
    # has the override field for it), NOT more exit-rule tuning; if a very
    # low v4 cutoff reproduces ~620 tok/s, that is the same win with a
    # simpler mechanism and v5 should be considered superseded rather than
    # shipped. It would also answer the question this batch cannot: whether
    # depth-8 is ever worth returning to on harder traffic, where the
    # saturation signal might actually reach 0.75.
    #
    # KEPT, DISABLED BY DEFAULT, for the same reason v2/v3 were: the
    # asymmetric-gate plumbing is verified correct (entry on entropy, exit
    # on realized accept-length, window cleared per episode, all confirmed
    # live in the step trace), the saturation-vs-mean-accept-length
    # reasoning is sound and reusable, and the negative result is
    # informative. Correctness is clean: 0 non-200s, 0 coherence problems,
    # 16/16 byte-identical across repeated temperature=0 runs, including
    # two copies of one prompt at different batch positions returning
    # identical text -- the direct check that the per-worker window steers
    # tree SHAPE only and never token SELECTION.

    # `entropy_gate_v6`: A CONTROLLED ISOLATION OF WHY V5 FAILED. v5's
    # measured result (see the block directly above) is unambiguous about
    # the OUTCOME -- the exit rule never fired once, the mode degenerated
    # into a one-way latch, and its 622 tok/s is the throughput of "run
    # depth-2 unconditionally", not of hysteresis. It is NOT unambiguous
    # about the CAUSE, and two very different diagnoses fit the same data:
    #
    #   (a) THE LATCH MECHANISM IS WRONG. Any design that stops re-asking
    #       the entry question every step will get stuck, because the
    #       information needed to leave the degraded state is precisely
    #       the information the degraded state destroys. Under this
    #       diagnosis v4's stateless every-step recheck is the ceiling and
    #       hysteresis is a dead end regardless of signal.
    #   (b) THE SIGNAL CHOICE WAS WRONG. Accept-length saturation was a
    #       bad EXIT signal specifically -- measured range min 0.172 /
    #       mean 0.471 / max 0.656 against a 0.75 threshold, i.e. a
    #       threshold set outside the signal's realized support. Under
    #       this diagnosis latching is fine and v5 simply steered on an
    #       observable whose achievable values never crossed the line.
    #
    # v6 SEPARATES THEM BY CHANGING EXACTLY ONE THING. Everything v5 has
    # is kept bit-identical: the same entry rule (batch-mean entropy above
    # entropy_gate_h_cutoff, via the SAME entropy_gate_v4_effective_h_
    # cutoff helper v4 and v5 both call), the same degraded shape (the
    # same shrunk real tree from the same entropy_gate_v4_shrunk_depth,
    # built by the same _entropy_gate_v4_ensure_shrunk_state), the same
    # latch, the same per-episode window-clear-on-entry, the same window
    # LENGTH. The ONLY difference is WHAT GOES IN THE WINDOW: v5 buffers
    # realized accept-length saturation fractions and compares their mean
    # to a separate 0.75 threshold; v6 buffers the raw _step_h_mean
    # entropy readings that entropy_gate/v4 already compute every step,
    # and exits when their windowed MEAN falls back BELOW the SAME
    # entropy_gate_h_cutoff that governs entry.
    #
    # WHY THE SAME CUTOFF DOES DOUBLE DUTY, AND WHY THAT IS STILL
    # HYSTERESIS. Entry tests ONE step's reading against 1.35; exit tests
    # an 8-STEP AVERAGE against 1.35. Those are different tests even
    # though the number is the same, and the gap between them IS the
    # hysteresis band: a single lucky sub-cutoff step cannot promote (it
    # only moves the average by 1/8th), while a sustained genuine drop
    # does. This deliberately avoids adding a second tunable -- v5's
    # post-mortem showed its failure was an UNSWEPT threshold sitting
    # outside the signal's support, and reusing an already-calibrated
    # number is the direct way to not repeat that mistake. It also makes
    # the v4/v6 comparison exactly interpretable: v4 is "exit when this
    # step is below 1.35", v6 is "exit when the last 8 steps average
    # below 1.35", same signal, same threshold, smoothing alone.
    #
    # THE FALSIFIABLE PREDICTION, stated before measuring. Unlike v5's
    # saturation signal, entropy's realized support is KNOWN to straddle
    # this threshold: the same step traces that motivated v5 recorded
    # _step_h_mean swinging 0.26 to 1.85 within a 30-step window, so an
    # 8-step average of that signal manifestly CAN land below 1.35. If
    # diagnosis (b) is right, v6 exits repeatedly and shows many genuine
    # enter/exit cycles per request. If v6 ALSO latches one-way, then the
    # entropy average must be sitting above 1.35 essentially always while
    # degraded -- which would mean v4's 75%-of-steps-above-cutoff firing
    # rate is really "almost always above", the smoothing removes the
    # remaining 25%, and diagnosis (a) gains real support. Either result
    # is informative; the transition COUNT, not the throughput, is the
    # measurement this mode exists to produce, because v5 already proved
    # throughput alone cannot distinguish a working gate from a latch.
    entropy_gate_v6_exit_window: int = 8
    # MATCHED TO entropy_gate_v5_exit_window's default of 8 ON PURPOSE,
    # and that is the entire justification -- v6 is a single-variable A/B
    # against v5, so its window length must not be a second variable. K=8
    # was NOT swept for v5 either (see that field's "NOT swept; a
    # defensible first value" note, and its lower/upper-bound reasoning:
    # long enough to average out the ~30-step entropy noise that motivated
    # the design, short enough that the pure promotion LAG it imposes
    # stays a small fraction of a typical shrunk stretch). Inheriting an
    # unswept value is a known weakness carried forward deliberately: if
    # v6 and v5 differ, the window length is held constant and cannot be
    # the explanation, which is the only property that matters here.
    # v6 uses NO separate exit threshold field on purpose -- exit keys off
    # entropy_gate_h_cutoff, the same field entry uses. See the block
    # above for why introducing a second unswept number is exactly the
    # mistake v5's post-mortem identified.
    #
    # ================= MEASURED RESULT -- v6 ==============================
    # THE HYPOTHESIS IS CONFIRMED: v5's failure was THE SIGNAL CHOICE, NOT
    # THE LATCH MECHANISM. v6 keeps v5's latch verbatim and swaps only the
    # exit signal; the latch then works. 10 random HumanEval groups
    # (random.seed(101)), n=16, MT=64, temperature=0, NPASS=3 median
    # (results/10randombins_v6_spec.json):
    #
    #   arm                 tok/s   e2e p50    MAT    shrunk   fails
    #   echo_full bd8       402.2   2182.5ms   3.445    --       0
    #   entropy_gate        402.8   2187.0ms   3.429    --       0
    #   entropy_gate_v4     410.0   2136.4ms   3.401    15%      0
    #   entropy_gate_v5     682.5   1295.6ms   2.550    89%      0
    #   entropy_gate_v6     449.2   1941.2ms   3.274    34%      0
    #
    # All four prior arms reproduce their recorded values within ~1%
    # (402.4/403.2/410.0/682.5 recorded), confirming v6 is purely additive.
    #
    # THE MEASUREMENT THAT MATTERS -- EPISODE STRUCTURE, not throughput.
    # v5 proved tok/s cannot distinguish a working gate from a latch, so
    # the deciding statistic is how long each degraded episode lasts
    # (results/v6_transitions_analysis.json, from STEP_TIME_LOG):
    #
    #   mode  steps  shrunk  episodes  ep-len median  ep-len max
    #   v4    2183   18.3%     141           2            17
    #   v5    2729   91.5%      50          28           293
    #   v6    1556   36.1%      61           8            23
    #
    # v6's median episode is EXACTLY 8 = entropy_gate_v6_exit_window. The
    # gate enters, fills its window, and exits at the first structurally
    # legal opportunity -- the precise signature of an exit rule that
    # fires. v4 flaps (median 2, on single-step noise); v5 latches (median
    # 28, max 293 -- episodes run until the request ends). v6 sits exactly
    # between, by construction rather than by tuning.
    #
    # AND THE SIGNAL IS REACHABLE, which is the whole difference from v5.
    # v6's windowed-average entropy sits BELOW the 1.35 cutoff on 53.8% of
    # logged samples (min 0.144, mean 1.319, max 1.859) -- it genuinely
    # crosses in both directions. v5's saturation window measured min
    # 0.172 / mean 0.471 / MAX 0.656 against a 0.75 threshold and never
    # crossed once. Same latch, same window length, same degraded shape;
    # only the signal differs, and only the signal was ever broken.
    #
    # HONEST ACCOUNTING OF THE THROUGHPUT NUMBER. v6's +39 tok/s over v4
    # (+9.5%) is real and consistent (v6 wins on 10 of 10 groups), but it
    # is NOT evidence that hysteresis is intrinsically valuable. v5's
    # post-mortem established that throughput on this workload tracks the
    # shrunk-step FRACTION almost directly, and v6's 34% sits between v4's
    # 15% and v5's 89% exactly as its 449 sits between 410 and 682. A
    # fixed-cutoff v4 tuned to spend 34% of steps shrunk would plausibly
    # land in the same place with a simpler mechanism -- that comparison
    # is UNMEASURED and is the honest next sweep, the same one v5's
    # post-mortem already called for. What v6 establishes is narrower and
    # methodological: latching is implementable and controllable, so the
    # design space v5 appeared to close is in fact open.
    #
    # WHERE V6 IS GENUINELY BETTER THAN V5, on the metric v5 destroyed:
    # MAT 3.274 vs 2.550. v6 really does return to the full tree and
    # accept more tokens per step; v5's MAT collapse was the fingerprint
    # of a mode that never went back. v6 also responds to real difficulty
    # -- shrunk fraction ranged 28% (easy groups) to 52% (the hardest
    # group, h_avg 1.243), while v5 pinned at 89-100% regardless.
    #
    # CORRECTNESS: 320 requests across all 10 groups, 0 failures, 0 empty
    # outputs, 160/160 byte-identical on the temperature=0 determinism
    # re-run, coherent output -- the same bar every mode this session met.
    #
    # KEPT, DISABLED BY DEFAULT via the existing entropy_gate_bypass_
    # enabled flag (verified: with the stock default both should_enter_
    # shrink_v6 and should_exit_shrink_v6 return False, so no new default
    # was needed).

    def should_bypass_speculation(self, batch_h_mean: float | None) -> bool:
        """`entropy_gate` only: True iff this decode step's batch_h_mean
        exceeds entropy_gate_h_cutoff, i.e. speculative decoding should be
        skipped for this step in favor of a plain single-token decode.

        ALWAYS False unless entropy_gate_bypass_enabled=True -- see that
        field's docstring for the confirmed, unfixed SGLang attention-
        kernel crash this guards against. With the default False,
        entropy_gate degrades to entropy_v6's exact continuous depth
        scaling (fully correct, crash-free): a real, working mode today,
        just without the bypass mechanism the spec ultimately asked for.

        batch_h_mean=None (idle batch, or topk<=1) never bypasses -- same
        "no signal, no action" convention entropy_v6/v8/v9/v10's
        effective_budget_depth already uses.

        entropy_gate_bypass_dwell_steps is NOT consulted here yet (see its
        field docstring) -- this method is a stateless, one-shot check;
        hysteresis would need the caller to track consecutive step counts,
        deliberately left out of this first implementation.
        """
        if self.mode != "entropy_gate" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return batch_h_mean > self.entropy_gate_h_cutoff

    def select_kept_rows_by_entropy(self, row_h: "list[float] | None") -> "list[int] | None":
        """`entropy_gate_v2` only: given this step's PER-ROW depth-0 top-k
        entropies (nats, same quantity _step_h_mean averages), return the
        row indices that should participate in this step's real draft +
        verify. Rows NOT returned are excluded outright -- no draft, no
        verify, no token, seq_len unchanged (see entropy_gate_v2_min_kept_
        rows's docstring for the full rationale and the budget-transfer
        argument).

        Returns None to mean "no filtering at all" -- used for every mode
        other than entropy_gate_v2, when the bypass flag is off, when there
        is no entropy signal (idle batch, or topk<=1, matching the same
        "no signal, no action" convention should_bypass_speculation and
        effective_budget_depth already use), and -- importantly -- when the
        cutoff happens to keep every row anyway. That last case is not just
        an optimization: returning None lets the worker skip
        ScheduleBatch.filter_batch and the whole re-expansion path entirely
        on a step where they would be identity transforms, so a batch that
        is uniformly below cutoff costs exactly what plain echo_full costs.

        The keep rule is a plain per-row threshold, h_row <= cutoff, using
        the SAME entropy_gate_h_cutoff entropy_gate applies to the batch
        mean. Reusing that constant rather than calibrating a separate
        per-row one is deliberate: the cutoff was measured as a BREAK-EVEN
        point between speculating and not (see entropy_gate_h_cutoff's
        docstring -- the real-no-spec 45-bin comparison, crossover at
        h~=1.348), and that break-even question is asked of a single row's
        acceptance behaviour in the first place. Applying it to a mean was
        the approximation; applying it per row is the thing it actually
        measures. Note this means v2 and entropy_gate agree exactly on a
        HOMOGENEOUS batch and diverge only as batch_h_std grows, which is
        the intended experimental contrast.

        The entropy_gate_v2_min_kept_rows floor is enforced by keeping the
        n lowest-entropy rows when the threshold alone would keep fewer
        (including zero) -- never by keeping an arbitrary prefix.
        """
        if self.mode != "entropy_gate_v2" or not self.entropy_gate_bypass_enabled:
            return None
        # v2 keeps reading the SHARED field: it was calibrated and measured
        # at 1.35 and nothing here re-tunes it (see entropy_gate_v3_h_cutoff).
        return self._split_rows_by_entropy_cutoff(row_h, self.entropy_gate_h_cutoff)

    def _split_rows_by_entropy_cutoff(self, row_h: "list[float] | None",
                                      cutoff: float) -> "list[int] | None":
        """The per-row partition shared by entropy_gate_v2 and
        entropy_gate_v3, factored out so the two modes provably split the
        SAME rows and differ only in what the worker then does with the
        half this returns. `cutoff` is passed in rather than read off self
        because the two modes now read DIFFERENT fields (v2:
        entropy_gate_h_cutoff, v3: entropy_gate_v3_h_cutoff) while still
        sharing this identical arithmetic -- the threshold VALUE differs,
        the partition LOGIC provably does not.
        Callers own the mode/flag checks; this is pure
        threshold arithmetic.

        None means "no split": no entropy signal, or the cutoff kept every
        row anyway (see select_kept_rows_by_entropy for why the identity
        case must be reported as None rather than as a full index list).
        """
        if not row_h:
            return None
        kept = [i for i, h in enumerate(row_h) if h <= cutoff]
        floor = max(1, int(self.entropy_gate_v2_min_kept_rows))
        if len(kept) < floor:
            # Threshold was too aggressive for this batch -- fall back to
            # the `floor` lowest-entropy rows (ties broken by row index for
            # determinism, which matters because a temperature=0 request
            # must produce the same output run to run; see this mode's
            # smoke-test protocol). min(floor, len) so a batch smaller than
            # the floor keeps all of itself rather than IndexError-ing.
            order = sorted(range(len(row_h)), key=lambda i: (row_h[i], i))
            kept = sorted(order[: min(floor, len(row_h))])
        if len(kept) == len(row_h):
            # Identity filter -- tell the worker to take the untouched
            # fast path (see this docstring's second paragraph).
            return None
        return kept

    def select_kept_rows_by_entropy_v3(self, row_h: "list[float] | None") -> "list[int] | None":
        """`entropy_gate_v3` only: the identical partition
        select_kept_rows_by_entropy computes for v2 -- rows whose own
        entropy is at or below entropy_gate_h_cutoff get the REAL
        draft()+verify() tree -- but with a different meaning for the rows
        it leaves out. Under v2 an omitted row is EXCLUDED (no work, no
        token). Under v3 it is DEMOTED: it still runs, through the cheap
        1-node trivial verify entropy_gate uses for its whole-batch bypass,
        and still decodes exactly one real token this step. See
        entropy_gate_v3's block comment above for why that single change is
        the whole difference between the two modes.

        Returns None to mean "no split at all", on exactly v2's conditions:
        any other mode, the bypass flag off, no entropy signal (idle batch
        or topk<=1), or a cutoff that happens to keep every row -- that
        last case letting the worker skip the filter, the second verify and
        the merge entirely, so a uniformly-below-cutoff batch costs exactly
        what plain echo_full costs.

        DELIBERATELY delegates the threshold arithmetic to the v2 method
        (via a temporary mode view) instead of restating it: the two modes
        are an A/B on what happens to the split's second half, and a
        divergence in how the split ITSELF is computed would silently
        confound that comparison. The one place v3 must NOT reuse v2's
        answer is the all-kept short-circuit interacting with the floor,
        and that is shared logic too, so it stays consistent by
        construction.

        The entropy_gate_v2_min_kept_rows floor applies unchanged (see its
        docstring): a step may not filter the real-tree half below it, and
        when the threshold would, the LOWEST-entropy rows are kept. Under
        v3 that floor is a smaller lever than under v2 -- the rows it does
        not save are decoding anyway -- but it still guards the empty-
        keep_indices hazard, which is a shape-safety property of
        filter_batch, not a throughput policy.
        """
        if self.mode != "entropy_gate_v3" or not self.entropy_gate_bypass_enabled:
            return None
        # The one intentional divergence from v2: v3 thresholds against its
        # OWN field, because the shared one is a batch-MEAN calibration and
        # applying it per-row demotes 73% of rows (measured -- see
        # entropy_gate_v3_h_cutoff's table). The partition ARITHMETIC below
        # is still literally the same code v2 runs, so the modes remain an
        # A/B on what happens to the split's second half.
        return self._split_rows_by_entropy_cutoff(row_h, self.entropy_gate_v3_h_cutoff)

    def should_shrink_speculation(self, batch_h_mean: float | None) -> bool:
        """`entropy_gate_v4` only: True iff this decode step's batch_h_mean
        is above the cutoff, i.e. the batch is too uncertain to be worth a
        full budget_depth=8 tree and should get the SHRUNK real tree
        (entropy_gate_v4_shrunk_depth steps) instead.

        Deliberately a SEPARATE method from should_bypass_speculation
        rather than a widened mode check inside it. The two answer
        different questions -- "skip speculation entirely" vs "speculate
        less" -- and they route to different worker branches (trivial
        verify vs a real draft()). Widening should_bypass_speculation's
        mode tuple would make an entropy_gate_v4 step return True from a
        method named "should BYPASS", and every existing call site that
        reads that name (the dwell/streak/probe bookkeeping, the
        vocab_h diagnostic, the Strategy-B draft-extend skip) would then
        silently apply entropy_gate's bypass semantics to a step that is
        really running a tree. Keeping them separate is what makes v4
        purely additive to entropy_gate/v2/v3.

        Same guards as should_bypass_speculation, for the same reasons:
        ALWAYS False unless entropy_gate_bypass_enabled=True (v4 ships
        disabled by default under the SAME flag -- no new default needed,
        confirmed: with the flag off this returns False on every step and
        entropy_gate_v4 degrades to entropy_v6's continuous depth scaling
        plus echo_full row survival, identical to what entropy_gate does
        with the flag off), and batch_h_mean=None (idle batch, or topk<=1)
        never shrinks -- the same "no signal, no action" convention every
        entropy mode here uses.

        NOTE v4 does NOT inherit the bypass path's crash exposure. The
        confirmed-unfixed extend_attention_fwd illegal memory access
        entropy_gate_bypass_enabled guards against requires a
        draft_token_num=1 trivial verify to FOLLOW real spec steps for the
        same request (see that field's docstring). v4 never constructs a
        trivial verify at all -- both of its shapes run a real
        draft()+verify() with draft_token_num >= 16 -- so the shape
        transition that triggers the bug is one v4 cannot perform. The
        flag is still honored so the mode stays opt-in and the shipped
        default is unchanged.
        """
        if self.mode != "entropy_gate_v4" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return batch_h_mean > self.entropy_gate_v4_effective_h_cutoff()

    def entropy_gate_v4_effective_h_cutoff(self) -> float:
        """The cutoff entropy_gate_v4 actually gates on: its own
        entropy_gate_v4_h_cutoff when set, else the shared (calibrated)
        entropy_gate_h_cutoff.

        The sentinel is "< 0" rather than None so the field stays a plain
        float that from_dict can parse with the same float(d.get(...))
        one-liner every other knob in this class uses -- and a negative
        entropy is meaningless anyway (Shannon entropy over a
        renormalized top-k distribution is >= 0), so no real cutoff value
        is shadowed by the sentinel.
        """
        if self.entropy_gate_v4_h_cutoff is not None and self.entropy_gate_v4_h_cutoff >= 0.0:
            return float(self.entropy_gate_v4_h_cutoff)
        return float(self.entropy_gate_h_cutoff)

    def entropy_gate_v5_shrunk_accept_ceiling(self) -> int:
        """The largest accept_len a row can possibly report while the
        entropy_gate_v5 degraded (shrunk) tree is active.

        entropy_gate_v4_shrunk_depth drafted tokens, plus the bonus token
        -- accept_lens includes the bonus everywhere in the worker (see
        _entropy_gate_v3_merge_outputs and STEP_TIME_LOG's mean_accept_len,
        both of which use that convention), so the ceiling is depth + 1.
        Derived rather than configured on purpose: expressing the exit
        rule relative to the LIVE depth is what keeps the saturation
        threshold meaningful when entropy_gate_v4_shrunk_depth is swept
        (see entropy_gate_v5_exit_saturation's docstring).
        """
        return max(1, int(self.entropy_gate_v4_shrunk_depth)) + 1

    def should_enter_shrink_v5(self, batch_h_mean: float | None) -> bool:
        """`entropy_gate_v5` only: the ENTRY half of the asymmetric gate --
        True iff this step's batch_h_mean is above the cutoff, i.e. the
        batch looks too uncertain for the full tree and should drop to the
        shrunk one.

        DELIBERATELY IDENTICAL to should_shrink_speculation's rule, on the
        SAME shared entropy_gate_h_cutoff (via v4's effective-cutoff
        helper, so a v4 cutoff override applies to v5 too and the two modes
        cannot silently diverge on entry). That is the point: v5 is an A/B
        against v4 on the EXIT rule alone, so entry must be bit-identical
        or the comparison is confounded. Kept as a separate method only
        because the mode check differs.

        Same guards as every other gate method here: ALWAYS False unless
        entropy_gate_bypass_enabled=True (v5 ships disabled by default
        under the SAME existing flag -- confirmed no new default is
        needed: with the flag off this returns False on every step and
        entropy_gate_v5 degrades to entropy_v6's continuous depth scaling
        plus echo_full row survival, exactly as entropy_gate/v4 do), and
        batch_h_mean=None never enters.
        """
        if self.mode != "entropy_gate_v5" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return batch_h_mean > self.entropy_gate_v4_effective_h_cutoff()

    def should_exit_shrink_v5(self, accept_window: "list[float] | None") -> bool:
        """`entropy_gate_v5` only: the EXIT half of the asymmetric gate --
        True iff the rolling window of realized per-step SATURATION
        FRACTIONS is full AND its mean is at or above
        entropy_gate_v5_exit_saturation, i.e. the shrunk tree has been
        consistently running out of its own depth and the batch has earned
        promotion back to the full tree.

        `accept_window` is a list of per-step saturation fractions (each
        the fraction of that step's rows whose accept_len hit the shrunk
        tree's ceiling -- the caller computes it from batch_output.
        accept_lens, which verify() already returns). NOT raw accept
        lengths: see entropy_gate_v5_exit_saturation's docstring for why
        thresholding the mean accept length is close to meaningless when
        the degraded state caps that mean, and why "hitting the tree's own
        ceiling" is the observable that actually carries "a bigger tree
        would accept more".

        REQUIRES A FULL WINDOW. A window shorter than
        entropy_gate_v5_exit_window returns False, which is what makes
        this hysteresis rather than a re-tuned instantaneous check: on
        entering the degraded state the caller clears the window, so v5
        is structurally incapable of promoting before it has observed
        entropy_gate_v5_exit_window real steps of evidence. That is the
        single behavioural difference from v4, which can promote on the
        very next step.
        """
        if self.mode != "entropy_gate_v5" or not self.entropy_gate_bypass_enabled:
            return False
        window = max(1, int(self.entropy_gate_v5_exit_window))
        if not accept_window or len(accept_window) < window:
            return False
        recent = accept_window[-window:]
        return (sum(recent) / len(recent)) >= self.entropy_gate_v5_exit_saturation

    def should_enter_shrink_v6(self, batch_h_mean: float | None) -> bool:
        """`entropy_gate_v6` only: the ENTRY half -- True iff this step's
        batch_h_mean exceeds the cutoff, i.e. drop into the shrunk tree.

        DELIBERATELY IDENTICAL to should_enter_shrink_v5 (and so to v4's
        should_shrink_speculation), on the SAME shared, calibrated cutoff
        via the SAME entropy_gate_v4_effective_h_cutoff helper. v6 exists
        to isolate the EXIT signal; if entry differed by even a threshold
        lookup the v5-vs-v6 comparison would measure two changes at once.

        batch_h_mean=None (idle batch, or topk<=1) never enters -- same
        "no signal, no action" convention every other gate here uses.

        ALWAYS False unless entropy_gate_bypass_enabled=True; v6 ships
        disabled by default like v2-v5, so with stock config the mode
        degrades to entropy_v6's continuous depth scaling.
        """
        if self.mode != "entropy_gate_v6" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return batch_h_mean > self.entropy_gate_v4_effective_h_cutoff()

    def should_exit_shrink_v6(self, h_window: "list[float] | None") -> bool:
        """`entropy_gate_v6` only: the EXIT half -- True iff the rolling
        window of recent _step_h_mean readings is FULL and their mean has
        fallen back BELOW entropy_gate_h_cutoff (via the same effective-
        cutoff helper entry uses).

        THE ONE LINE THAT DIFFERS FROM V5. should_exit_shrink_v5 reads a
        window of realized accept-length saturation fractions and compares
        their mean UP against a separate entropy_gate_v5_exit_saturation
        threshold; this reads a window of the raw entropy signal already
        computed every step and compares its mean DOWN against the entry
        cutoff. Same window length, same latch, same clear-on-entry, same
        degraded shape -- see the entropy_gate_v6 block above for why that
        single swap is what distinguishes "the latch mechanism is wrong"
        from "saturation was an unreachable signal".

        REQUIRES A FULL WINDOW, exactly as v5 does: fewer than
        entropy_gate_v6_exit_window samples returns False. Combined with
        the caller clearing the window on entry, this is what makes v6
        hysteresis rather than v4 with extra steps -- v6 structurally
        cannot promote before observing entropy_gate_v6_exit_window real
        shrunk steps, no matter how low entropy goes, while v4 promotes on
        the very next step. Note this is a STRICT `<` against the same
        cutoff entry uses `>` on, so the two rules cannot both hold on a
        constant signal and there is no oscillation at the boundary.
        """
        if self.mode != "entropy_gate_v6" or not self.entropy_gate_bypass_enabled:
            return False
        window = max(1, int(self.entropy_gate_v6_exit_window))
        if not h_window or len(h_window) < window:
            return False
        recent = h_window[-window:]
        return (sum(recent) / len(recent)) < self.entropy_gate_v4_effective_h_cutoff()

    def effective_dwell_steps(self, batch_h_mean: float | None) -> int:
        """Strategy B's dwell floor, entropy-dependent: entropy_gate_
        bypass_dwell_steps_high at/above entropy_gate_dwell_h_threshold,
        else entropy_gate_bypass_dwell_steps. See entropy_gate_bypass_
        dwell_steps's docstring for the measured 5-bin sweep motivating
        this split -- a single flat dwell loses real throughput on one
        side of the range no matter which value is picked.

        batch_h_mean=None (no signal) uses the LOW-entropy value, same
        "no signal, no action" convention as should_bypass_speculation.
        """
        if batch_h_mean is not None and batch_h_mean >= self.entropy_gate_dwell_h_threshold:
            return self.entropy_gate_bypass_dwell_steps_high
        return self.entropy_gate_bypass_dwell_steps

    @classmethod
    def from_env(cls) -> "BudgetGate":
        return cls(
            mode=os.environ.get("BUDGET_GATE_MODE", "uniform"),
            budget_depth=float(os.environ.get("BUDGET_DEPTH", "4")),
            tau=_parse_tau(os.environ.get("BUDGET_TAU", "0:0.20,2:0.35,4:0.50")),
            mvss_quantile=float(os.environ.get("BUDGET_QUANTILE", "0.5")),
        )

    @classmethod
    def from_dict(cls, d: dict) -> "BudgetGate":
        tau = d.get("tau", "0:0.20,2:0.35,4:0.50")
        return cls(
            mode=d.get("mode", "uniform"),
            budget_depth=float(d.get("budget_depth", 4)),
            tau=_parse_tau(tau) if isinstance(tau, str) else {int(k): float(v) for k, v in tau.items()},
            mvss_quantile=float(d.get("mvss_quantile", 0.5)),
            tau_floor=float(d.get("tau_floor", 0.02)),
            floor_scale=float(d.get("floor_scale", 0.05)),
            revival_scale=float(d.get("revival_scale", 0.10)),
            revival_frac=float(d.get("revival_frac", 0.5)),
            echo_revival_budget_frac=float(d.get("echo_revival_budget_frac", 0.25)),
            min_active=int(d.get("min_active", 1)),
            dynamic_budget=bool(d.get("dynamic_budget", False)),
            kv_low=float(d.get("kv_low", 0.30)),
            kv_high=float(d.get("kv_high", 0.80)),
            depth_min_scale=float(d.get("depth_min_scale", 0.75)),
            entropy_lambda=float(d.get("entropy_lambda", 0.20)),
            tau_ratio=float(d.get("tau_ratio", 0.10)),
            entropy_score_floor=float(d.get("entropy_score_floor", -1.5)),
            entropy_v3_h_threshold=float(d.get("entropy_v3_h_threshold", 0.5)),
            entropy_v3_suppress_scale=float(d.get("entropy_v3_suppress_scale", 0.01)),
            entropy_v4_pmax_floor=float(d.get("entropy_v4_pmax_floor", 0.15)),
            entropy_v5_h_ref=float(d.get("entropy_v5_h_ref", 1.372)),
            entropy_v5_mult_min=float(d.get("entropy_v5_mult_min", 0.5)),
            entropy_v5_mult_max=float(d.get("entropy_v5_mult_max", 2.0)),
            entropy_v5_sensitivity=float(d.get("entropy_v5_sensitivity", 0.5)),
            entropy_v6_h_ref=float(d.get("entropy_v6_h_ref", 1.372)),
            entropy_v6_depth_min_scale=float(d.get("entropy_v6_depth_min_scale", 0.6)),
            entropy_v6_depth_max_scale=float(d.get("entropy_v6_depth_max_scale", 1.5)),
            entropy_v6_sensitivity=float(d.get("entropy_v6_sensitivity", 0.5)),
            entropy_v6_reversed=bool(d.get("entropy_v6_reversed", False)),
            entropy_v8_low_cut=float(d.get("entropy_v8_low_cut", 1.428)),
            entropy_v8_high_cut=float(d.get("entropy_v8_high_cut", 1.607)),
            entropy_v8_bd_low=float(d.get("entropy_v8_bd_low", 9.0)),
            entropy_v8_bd_mid=float(d.get("entropy_v8_bd_mid", 8.0)),
            entropy_v8_bd_high=float(d.get("entropy_v8_bd_high", 7.0)),
            entropy_v10_split=float(d.get("entropy_v10_split", 1.5862)),
            entropy_v10_bd_low=float(d.get("entropy_v10_bd_low", 9.0)),
            entropy_v10_bd_high=float(d.get("entropy_v10_bd_high", 7.0)),
            entropy_gate_h_cutoff=float(d.get("entropy_gate_h_cutoff", 1.35)),
            entropy_gate_v3_h_cutoff=float(d.get("entropy_gate_v3_h_cutoff", 1.958)),
            entropy_gate_bypass_enabled=bool(d.get("entropy_gate_bypass_enabled", False)),
            entropy_gate_warm_drafter_on_bypass=bool(d.get("entropy_gate_warm_drafter_on_bypass", True)),
            entropy_gate_probe_interval=int(d.get("entropy_gate_probe_interval", 4)),
            entropy_gate_bypass_dwell_steps=int(d.get("entropy_gate_bypass_dwell_steps", 0)),
            entropy_gate_bypass_dwell_steps_high=int(d.get("entropy_gate_bypass_dwell_steps_high", 4)),
            entropy_gate_dwell_h_threshold=float(d.get("entropy_gate_dwell_h_threshold", 1.55)),
            entropy_gate_v2_min_kept_rows=int(d.get("entropy_gate_v2_min_kept_rows", 1)),
            entropy_gate_v4_h_cutoff=float(d.get("entropy_gate_v4_h_cutoff", -1.0)),
            entropy_gate_v4_shrunk_depth=int(d.get("entropy_gate_v4_shrunk_depth", 2)),
            entropy_gate_v5_exit_window=int(d.get("entropy_gate_v5_exit_window", 8)),
            entropy_gate_v5_exit_saturation=float(d.get("entropy_gate_v5_exit_saturation", 0.75)),
            entropy_gate_v6_exit_window=int(d.get("entropy_gate_v6_exit_window", 8)),
        )

    def effective_budget_depth(self, kv_occupancy: float | None, batch_h_mean: float | None = None) -> float:
        """budget_depth scaled down as KV cache occupancy rises (dynamic_budget,
        TESTED AND REJECTED -- see module docstring) OR scaled by active-batch
        difficulty (entropy_v6). Both are opt-in and mutually exclusive in
        practice (only entropy_v6 sets its mode; dynamic_budget is off by
        default): `dynamic_budget` branch runs first and returns, so a
        combination isn't reachable via normal control-file configs -- kept
        simple rather than defining an interaction that's never been tested.

        kv_occupancy=None (KV pool handle unavailable) or dynamic_budget=False
        both fall back to the static budget_depth unchanged for THAT branch,
        so this is a strict opt-in: every arm's existing behavior is
        reproduced exactly when the caller doesn't pass an occupancy reading
        or doesn't set dynamic_budget in the control file.

        Below kv_low: full budget_depth (matches every other arm's behavior
        when the pool has slack). At/above kv_high: depth_min_scale *
        budget_depth. Linear interpolation between the two thresholds.

        entropy_v6: batch_h_mean is the ACTIVE batch's mean depth-0 entropy
        (a request-DIFFICULTY signal, not a resource-pressure one -- the
        thing dynamic_budget was missing, see its rejection note). Default
        direction (entropy_v6_reversed=False): low mean H (mostly-confident
        batch) scales budget_depth UP toward entropy_v6_depth_max_scale
        (affordable to go deeper); high mean H scales it DOWN toward
        entropy_v6_depth_min_scale (spend the pool on width instead).

        entropy_v6_reversed=True flips this. Added after a real 15-entropy-
        bin measurement (results/entropy_v6_vs_static_by_bin.json, n=16,
        rate=0, Llama-3.1-8B) found the ORIGINAL direction empirically
        backwards on this model/task: correlation(h_mean, echo_full_bd9_MAT
        - echo_full_bd7_MAT) = -0.197 (weak, but the WRONG sign for "high
        entropy favors shallower depth" -- if anything bd9, the deepest
        static option tested, won more often at HIGH entropy bins, not low
        ones: 5/15 bins overall, concentrated at h>1.6). Fitting the
        original (non-reversed) formula's effective-depth-per-bin against
        each bin's real best static bd matched only 7/15 bins within 1 step;
        the reversed direction (same h_ref, same |sensitivity|, just
        negated) matched 10/15 -- a real, if imperfect, improvement grounded
        in measurement, not re-derived from theory. Still linear in
        batch_h_mean vs entropy_v6_h_ref, clamped to the scale bounds --
        only the sign of the delta differs.
        """
        if self.dynamic_budget and kv_occupancy is not None:
            if kv_occupancy <= self.kv_low:
                scale = 1.0
            elif kv_occupancy >= self.kv_high:
                scale = self.depth_min_scale
            else:
                frac = (kv_occupancy - self.kv_low) / (self.kv_high - self.kv_low)
                scale = 1.0 - frac * (1.0 - self.depth_min_scale)
            return self.budget_depth * scale
        if self.mode in ("entropy_v6", "entropy_v7", "entropy_gate", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6") and batch_h_mean is not None:
            # entropy_v7 uses the IDENTICAL dynamic-budget formula as
            # entropy_v6 -- only its row-selection rule in select() differs
            # (entropy_v2's score/floor instead of echo_full's plain tau
            # threshold). Same h_ref/sensitivity/scale-bounds/reversed fields
            # are reused for both modes; there's no separate entropy_v7_h_ref.
            # entropy_gate is likewise a pure SUPERSET of entropy_v6 here --
            # identical scaling when NOT bypassed (see
            # should_bypass_speculation(), consulted by the WORKER before
            # this method is even called for a bypassed step -- see
            # forward_batch_generation's entropy_gate branch).
            #
            # entropy_gate_v4 joins for the same reason and with the same
            # semantics: below its cutoff it IS entropy_gate (identical
            # continuous scaling of a budget_depth=8 pool over an 8-step
            # tree). Above the cutoff the worker has already switched to
            # the shrunk shape, so speculative_num_steps is 2-3 and the
            # scaled budget_depth this returns (~4.8-12 for the measured
            # h range) exceeds the step count outright -- the pool is
            # non-binding there and the shrunk tree runs to its own depth,
            # which is the intended meaning of "fixed shrink" (the SHAPE
            # is what shrinks, not the pool). Deliberately NOT special-
            # cased to return the shrunk depth: the budget pool and the
            # tree shape are separate mechanisms, and forcing them to
            # agree here would silently re-introduce the row-truncation
            # gating that the shrunk shape is meant to replace.
            sign = -1.0 if self.entropy_v6_reversed else 1.0
            delta = sign * (self.entropy_v6_h_ref - batch_h_mean) * self.entropy_v6_sensitivity
            scale = 1.0 + delta  # non-reversed: H below ref -> deeper. reversed: H above ref -> deeper.
            scale = max(self.entropy_v6_depth_min_scale, min(self.entropy_v6_depth_max_scale, scale))
            return self.budget_depth * scale
        if self.mode in ("entropy_v8", "entropy_v9") and batch_h_mean is not None:
            # Discrete tercile threshold selection -- see entropy_v8_low_cut
            # etc.'s field comment for why this replaced the continuous
            # linear formula. self.budget_depth is IGNORED here (the three
            # entropy_v8_bd_* fields are the whole policy). entropy_v9
            # shares this IDENTICAL threshold depth choice with entropy_v8
            # -- only its row-selection rule in select() differs (entropy_v2's
            # score/floor, same relationship entropy_v7 has to entropy_v6).
            if batch_h_mean < self.entropy_v8_low_cut:
                return self.entropy_v8_bd_low
            elif batch_h_mean < self.entropy_v8_high_cut:
                return self.entropy_v8_bd_mid
            else:
                return self.entropy_v8_bd_high
        if self.mode == "entropy_v10" and batch_h_mean is not None:
            # Single learned split (see entropy_v10_split's field comment for
            # how it was fit). self.budget_depth is IGNORED here, same
            # pattern as entropy_v8/v9.
            if batch_h_mean < self.entropy_v10_split:
                return self.entropy_v10_bd_low
            else:
                return self.entropy_v10_bd_high
        return self.budget_depth

    def row_tau_mult(self, h0: torch.Tensor) -> torch.Tensor:
        """`entropy_v5` only: per-row tau multiplier from that row's OWN
        depth-0 entropy, computed ONCE per request (caller captures h0 at
        depth 0 before any gating narrows the batch, then narrows this
        multiplier in lockstep with active_idx exactly like cur_entropy_sum
        -- see the worker's _row0_tau_mult). Held fixed for the rest of the
        request: this is "how hard did this request look from the start",
        not a per-depth-refreshed signal.

        h0 : (active_rows,) depth-0 top-k-restricted entropy, nats.

        Linear in (h0 - entropy_v5_h_ref): below-reference (confident/easy)
        rows get multiplier < 1 (lower effective tau -> more permissive,
        survives longer); above-reference (uncertain/hard) rows get
        multiplier > 1 (higher effective tau -> stricter, cut sooner).
        Clamped to [entropy_v5_mult_min, entropy_v5_mult_max] so one
        pathological depth-0 entropy value can't zero out or blow up tau for
        that row.
        """
        delta = (h0 - self.entropy_v5_h_ref) * self.entropy_v5_sensitivity
        mult = 1.0 + delta
        return mult.clamp(self.entropy_v5_mult_min, self.entropy_v5_mult_max)

    def narrow_width(self, topk_p: torch.Tensor) -> torch.Tensor:
        """`entropy_v3` only: reshape a row's OWN fresh top-k distribution
        before it feeds select_top_k_tokens, so confident rows contribute
        less redundant width to the next depth's global top-k re-selection.

        topk_p : (active_rows, topk) this step's freshly-sampled top-k probs,
                 already row-aligned (this IS the parent-branch dimension at
                 this point in the loop -- one row per surviving branch).

        Returns a new tensor, same shape: rows whose entropy over their OWN
        distribution is below entropy_v3_h_threshold get every column past
        index 0 multiplied by entropy_v3_suppress_scale (not exactly zero,
        to avoid a degenerate all-zero row after downstream renormalization).
        Confident rows collapse toward contributing only their top-1
        candidate to the next select_top_k_tokens call; uncertain rows are
        untouched. No row-survival decision here -- that's still select()'s
        job one step later; this only reshapes what width is AVAILABLE to
        select from.
        """
        p = topk_p.clamp_min(1e-30)
        p = p / p.sum(dim=-1, keepdim=True)
        h = -(p * p.log()).sum(dim=-1)  # (active_rows,)
        confident = h < self.entropy_v3_h_threshold
        if not confident.any():
            return topk_p
        scale = torch.ones_like(topk_p)
        scale[confident, 1:] = self.entropy_v3_suppress_scale
        return topk_p * scale

    # ------------------------------------------------------------------
    def select(
        self,
        depth: int,
        confidence: torch.Tensor,
        max_rows: int,
        entropy_sum: torch.Tensor | None = None,
        step_top1: torch.Tensor | None = None,
        row_tau_mult: torch.Tensor | None = None,
        step_revival_cap: int | None = None,
    ) -> torch.Tensor:
        """Return bool keep-mask over the currently-active rows.

        depth       : current draft step (0-based)
        confidence  : (active_rows,) per-row cumulative path confidence
                      (product of per-step top-1 probabilities so far --
                      log(confidence) is the summed log-prob term every
                      mode implicitly uses).
        max_rows    : hard cap from remaining budget; <=0 means budget exhausted
        entropy_sum : (active_rows,) running sum of top-k-restricted Shannon
                      entropy over prior steps, in NATS (matches log()).
                      `entropy_v1` only; every other mode ignores it.
                      Caller-maintained: this gate has no per-row state
                      across calls, so accumulation lives in the worker
                      (mirrors how cur_positions is tracked there).
        step_top1   : (active_rows,) row-aligned best NEXT-step candidate
                      probability (non-cumulative, row-normalized over the
                      topk-restricted candidates), for tau_ratio's per-step
                      relative pruning. `entropy_v1` only. NOT the raw
                      per-forward-call topk_p tensor -- that's shaped
                      (active_rows*topk, topk) at depth>0 (leaf-slot layout
                      feeding select_top_k_tokens), not row-aligned; the
                      caller derives step_top1 from the same row-aligned
                      `scores`/`confidence`-shaped tensor instead.
        row_tau_mult: (active_rows,) per-row tau multiplier from that row's
                      OWN depth-0 entropy, held fixed for the whole request
                      (see row_tau_mult() docstring). `entropy_v5` only.
        step_revival_cap: K_max -- the call's ORIGINAL full budget pool
                      (batch * budget_depth), caller-computed ONCE and
                      passed UNCHANGED at every depth of the same call (NOT
                      a per-step or remaining-budget quantity, despite the
                      name -- kept for call-site continuity, consider
                      renaming to `call_k_max` if this sees more use).
                      `echo_full` (and modes sharing its revival branch)
                      uses this to cap Priority-2 revival's spend to
                      `echo_revival_budget_frac * K_max` CUMULATIVELY
                      across the whole call, tracked via
                      `self._revival_spent_this_call` (the worker MUST
                      reset this to 0 once per draft call -- see that
                      field's docstring). An earlier version tried
                      dividing the remaining pool by remaining steps
                      instead of tracking cumulative spend, but at
                      budget_depth values large relative to batch size
                      (e.g. budget_depth=8 on an 8-row batch, this
                      project's most-used config), K_max stays so generous
                      that EVERY per-step division of it still exceeds the
                      row count -- confirmed empirically the per-step
                      version never actually constrained anything; only
                      cumulative tracking across the whole call does. The
                      underlying defect this fixes: `max_rows` (the
                      REMAINING multi-step pool at this depth) is almost
                      always >> this step's own active-row count once a
                      few rows have already finished, so the old
                      `min(max_rows - kept, n)` slack cap collapsed to `n`
                      on nearly every gated step and revival silently
                      un-cut every row tau_d ever cut, making echo_full's
                      Priority-1 selectivity never survive to the final
                      mask at any budget_depth large enough to keep
                      max_rows generous (confirmed via direct
                      confidence-vs-tau logging: conf_min was below
                      tau_at_depth on ~every observed step, yet
                      keep_local.numel() always equalled the pre-revival
                      row count -- zero net cuts, ever, at budget_depth=8).
                      None (the default) preserves the OLD unbounded
                      behavior for any caller that hasn't been updated to
                      pass it -- opt-in, not a silent behavior change for
                      unmigrated call sites.
        """
        n = confidence.shape[0]

        if max_rows <= 0:
            # Budget exhausted. Keep exactly the best row rather than returning
            # an empty mask: the draft loop must still run every step so that
            # score_list/token_list stay full length for the verify-tree
            # assembly downstream (an early break hangs the scheduler). The
            # overrun this costs is bounded by (num_steps - budget_depth) * 1
            # row-step and is identical across policies, so arms stay comparable.
            mask = torch.zeros(n, dtype=torch.bool, device=confidence.device)
            mask[torch.argmax(confidence)] = True
            if _DEBUG_STATS_ON:
                _record_debug(f"{self.mode}#budget_exhausted", depth, n, max_rows, 1, 1)
            return mask
        if n <= self.min_active:
            if _DEBUG_STATS_ON:
                _record_debug(f"{self.mode}#trivial_min_active", depth, n, max_rows, n, n)
            return torch.ones(n, dtype=torch.bool, device=confidence.device)

        if self.mode == "uniform":
            # no selection by quality; budget cap alone decides
            mask = torch.ones(n, dtype=torch.bool, device=confidence.device)
        elif self.mode == "echo":
            # sparse per-depth absolute threshold: only gate at calibrated depths
            if depth in self.tau:
                mask = confidence > self.tau[depth]
            else:
                mask = torch.ones(n, dtype=torch.bool, device=confidence.device)
        elif self.mode == "mvss":
            q = torch.quantile(confidence.float(), self.mvss_quantile)
            mask = confidence > q
        elif self.mode == "priced":
            # Shadow price: drop only rows below an absolute quality floor.
            # No fixed fraction -- everything else that the pool can afford is
            # kept, and the affordability check below supplies the rationing.
            # When budget has slack this keeps every qualifying row (reducing
            # to `uniform`); scarcity alone decides when to cut.
            mask = confidence > self.tau_floor
        elif self.mode == "priced_scaled":
            # Same shadow-price rule as `priced`, but the floor itself tracks
            # the measured confidence decay instead of staying flat. A flat
            # floor is invisible at shallow depths (0.02 << typical depth-0
            # confidence) but becomes RELATIVELY aggressive at deep depths,
            # where ambient confidence has decayed toward the floor's own
            # value (Qwen3 depth-4 median 0.011 is already below the flat
            # 0.02 floor). Scaling the floor by the same calibrated tau_d
            # shape -- well below tau_d itself, so it stays much more
            # permissive than echo at every depth -- lets it hold a
            # consistent RELATIVE bar instead of a drifting one. Still a
            # single elementwise compare: no revival, no extra sync, same
            # cost profile as plain `priced`.
            mask = confidence > (self.floor_scale * _tau_at(self.tau, depth))
        elif self.mode == "priced_scaled_full":
            # `priced_scaled` + Priority-2 width revival, same mechanism
            # echo_full uses. Included as a variant despite an a-priori reason
            # to expect it UNDERPERFORMS both priced and priced_scaled: under
            # full slack (max_rows >= n) revival backfills every row the floor
            # just cut, which erases the exact behaviour that gives priced (and
            # priced_scaled) their edge over echo_full in the first place --
            # staying selective when echo_full's own Priority-2 doesn't. Kept
            # as its own mode so that hypothesis is testable, not assumed.
            mask = confidence > (self.floor_scale * _tau_at(self.tau, depth))
        elif self.mode == "priced_v2":
            # Same initial rule as priced_scaled; revival is handled
            # separately below with a stricter floor + slack cap so it can't
            # collapse onto echo_full's behaviour the way priced_scaled_full
            # does.
            mask = confidence > (self.floor_scale * _tau_at(self.tau, depth))
        elif self.mode in ("echo_full", "entropy_v3", "entropy_v6", "entropy_v8", "entropy_v10", "entropy_gate", "entropy_gate_v2", "entropy_gate_v3", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"):
            # entropy_v3, entropy_v6, entropy_v8, entropy_v10, and
            # entropy_gate all deliberately reuse echo_full's row-survival
            # rule UNCHANGED -- their own contribution happens elsewhere
            # (entropy_v3: generation-time width narrowing, see
            # narrow_width; entropy_v6/v8/v10/gate: budget_depth itself is
            # chosen/scaled by active-batch difficulty BEFORE this call, see
            # effective_budget_depth -- by the time select() runs, max_rows
            # already reflects that choice, so the row-survival RULE here is
            # identical to echo_full's). Isolating each mode's new mechanism
            # to one variable: any measured difference vs echo_full is
            # attributable to that mechanism alone. entropy_gate's OWN new
            # mechanism -- the bypass decision -- happens even earlier, in
            # the WORKER before select() is ever reached for a bypassed
            # step (see forward_batch_generation), so this branch only ever
            # runs for entropy_gate on a non-bypassed (SPEC) step.
            #
            # entropy_gate_v2 belongs here for the same one-variable
            # reason, one layer further out: its new mechanism (per-row
            # EXCLUSION, see select_kept_rows_by_entropy) has already
            # removed the high-entropy rows from the batch before draft()
            # is called, so by the time select() runs the rows it sees are
            # a pre-narrowed low-entropy subset competing under echo_full's
            # UNCHANGED tau/revival rule at the unchanged per-row
            # budget_depth. Any measured v2-vs-echo_full difference is
            # therefore attributable to the exclusion alone, exactly as
            # entropy_gate's is attributable to its bypass alone.
            #
            # entropy_gate_v3 belongs here for the identical reason, and
            # OMITTING it was a real crash, not a theoretical gap: with v3
            # missing from this tuple, select() fell through to the final
            # `else: raise ValueError(f"unknown BUDGET_GATE_MODE=...")` and
            # killed the scheduler the first time a v3 step reached
            # draft_forward's per-depth pruning
            # (ValueError: unknown BUDGET_GATE_MODE='entropy_gate_v3', via
            # draft_forward -> select). Any new mode added to this file
            # must be routed in BOTH this tuple and
            # the revival tuple below (v3 is deliberately absent from the
            # revival one, matching v2, so the two split modes share
            # identical row-survival behavior and stay comparable).
            if depth in self.tau:
                mask = confidence > self.tau[depth]
            else:
                mask = torch.ones(n, dtype=torch.bool, device=confidence.device)
        elif self.mode == "echo_dense":
            # Ablation: same threshold+revival mechanism as echo_full, but
            # evaluated at EVERY depth via step-hold interpolation from the
            # sparse calibrated tau schedule, rather than only the 3
            # significant depths ECHO specifies. Isolates gating granularity
            # (dense vs sparse) as the variable, holding the selection RULE
            # itself fixed -- the one structural difference between echo_full
            # and priced left after Priority-2 closed the row-selection gap.
            mask = confidence > _tau_at(self.tau, depth)
        elif self.mode == "entropy_v1":
            # Two changes vs every mode above, requested as "Entropy-Guided
            # A* Speculative Tree Search": (1) score paths by length-
            # normalized log-prob MINUS an entropy penalty, instead of raw
            # cumulative confidence; (2) prune by a threshold RELATIVE to
            # this step's own best candidate (tau_ratio), instead of an
            # offline-calibrated absolute tau. Scoped down from the original
            # proposal's true per-path A* search (host-side priority queue,
            # per-path KV-cache branching): that needs a rewrite of SGLang's
            # batched, fixed-topology draft loop and is out of scope here.
            # This keeps the same row-mask-over-a-fixed-shape-batch
            # mechanism every other mode uses, so it's directly comparable.
            #
            # Caveat: only the draft model's TOP-K distribution is ever
            # materialized (speculative_eagle_topk, not the full vocab) --
            # computing full-vocabulary Shannon entropy would mean an extra
            # full softmax per row per step, which the existing architecture
            # deliberately avoids. entropy_sum is a running sum of entropy
            # restricted to (and renormalized over) those top-k candidates:
            # a real, standard uncertainty proxy, just not the exact H(P)
            # the formula specifies over the full vocabulary.
            if entropy_sum is None or step_top1 is None:
                # Caller didn't wire the extra state through -- degrade to
                # the length-normalized log-prob term alone (lambda=0
                # equivalent) rather than silently using stale/wrong state.
                mask = confidence > 0  # confidence is always > 0; no-op cut
            else:
                d = depth + 1  # path length so far, including this step's pick
                log_conf = torch.log(confidence.clamp_min(1e-30))
                score = (log_conf - self.entropy_lambda * entropy_sum) / d
                thresh = self.tau_ratio * step_top1.max()
                mask = step_top1 >= thresh
                # score isn't used for the keep/cut decision (tau_ratio's
                # relative-threshold rule already fully determines mask) --
                # it's what the hard budget cap below ranks contested rows
                # by, taking over the role `confidence` plays for every
                # other mode. Swap it in.
                confidence = score
        elif self.mode == "entropy_v2":
            # entropy_v1's tau_ratio pruning was measured INERT at n=128
            # (scripts/diag_entropy_full_scaling.py: pass_rate=1.000 at
            # every depth -- comparing each row to the batch's single best
            # row makes the bar too low to matter once the batch is large
            # enough that someone is always near-certain). entropy_v2 drops
            # tau_ratio and makes the entropy-penalized score do the actual
            # keep/cut selection: an ABSOLUTE floor (entropy_score_floor,
            # calibrated from a real measured H-vs-acceptance correlation --
            # see results/feature_log_uniform.jsonl, r=-0.48 -- not batch-
            # relative, so it can't wash out at scale the way tau_ratio did.
            if entropy_sum is None or step_top1 is None:
                mask = confidence > 0  # degrade path, same as entropy_v1
            else:
                d = depth + 1
                log_conf = torch.log(confidence.clamp_min(1e-30))
                score = (log_conf - self.entropy_lambda * entropy_sum) / d
                mask = score > self.entropy_score_floor
                confidence = score  # rank contested rows by score under the cap, same pattern as entropy_v1
        elif self.mode == "entropy_v7":
            # entropy_v2's row-selection rule (entropy-penalized score vs an
            # ABSOLUTE floor -- see entropy_v2's comment above for why this
            # beats tau_ratio's batch-relative pruning) COMBINED with
            # entropy_v6's dynamic budget_depth (effective_budget_depth()
            # already reads self.mode in ("entropy_v6","entropy_v7") and
            # applies the identical h_ref-centered scaling to max_rows
            # before select() is ever called here). These two mechanisms are
            # orthogonal: v2 changes WHICH rows survive at each depth: v6
            # changes HOW MUCH depth budget the whole batch gets. Sharing
            # v2's exact selection code (not a re-derivation) so any future
            # v2 tuning stays in sync automatically.
            if entropy_sum is None or step_top1 is None:
                mask = confidence > 0  # degrade path, same as entropy_v1/v2
            else:
                d = depth + 1
                log_conf = torch.log(confidence.clamp_min(1e-30))
                score = (log_conf - self.entropy_lambda * entropy_sum) / d
                mask = score > self.entropy_score_floor
                confidence = score  # rank contested rows by score under the cap, same as entropy_v2
        elif self.mode == "entropy_v9":
            # entropy_v2's row-selection rule (identical to entropy_v7's
            # branch above) COMBINED with entropy_v8's DISCRETE threshold
            # depth choice instead of entropy_v6's continuous formula --
            # effective_budget_depth() already reads self.mode in
            # ("entropy_v8","entropy_v9") and applies the tercile threshold
            # to max_rows before select() runs here. Same relationship as
            # entropy_v7-to-entropy_v6, just against v8 instead.
            if entropy_sum is None or step_top1 is None:
                mask = confidence > 0  # degrade path, same as entropy_v1/v2/v7
            else:
                d = depth + 1
                log_conf = torch.log(confidence.clamp_min(1e-30))
                score = (log_conf - self.entropy_lambda * entropy_sum) / d
                mask = score > self.entropy_score_floor
                confidence = score  # rank contested rows by score under the cap, same as entropy_v2/v7
        elif self.mode == "entropy_v4":
            # Per-step floor: cut the instant THIS depth's step_top1 (the
            # draft model's own top-1 probability for its freshest pick,
            # non-cumulative) drops below entropy_v4_pmax_floor. Contrast
            # with entropy_v2's score, which is a cumulative running
            # product/sum -- a single bad step there gets averaged against
            # every prior good step and may never cross the floor, whereas
            # v4 reacts to local collapse immediately, closer to "terminate
            # instantly on low margin" than v2's smoothed rule. Ranking
            # under the hard budget cap still uses cumulative `confidence`
            # (unchanged) -- only keep/cut uses the step-local signal.
            if step_top1 is None:
                mask = confidence > 0  # degrade path, same as entropy_v1/v2
            else:
                mask = step_top1 > self.entropy_v4_pmax_floor
        elif self.mode == "entropy_v5":
            # Same tau-based rule as echo_full, but tau[depth] is scaled by
            # THIS ROW'S OWN per-request multiplier (row_tau_mult, fixed
            # from depth-0 entropy -- see row_tau_mult()'s docstring), not
            # applied uniformly to the whole batch. A request that looked
            # easy from the start gets a lower effective tau at every depth
            # (survives longer); one that looked hard gets a higher
            # effective tau (cut sooner) -- the same tau SCHEDULE, applied
            # per-request instead of batch-globally.
            base_tau = self.tau.get(depth)
            if base_tau is None:
                mask = torch.ones(n, dtype=torch.bool, device=confidence.device)
            elif row_tau_mult is None:
                mask = confidence > base_tau  # degrade to echo_full's rule
            else:
                mask = confidence > (base_tau * row_tau_mult)
        else:
            raise ValueError(f"unknown BUDGET_GATE_MODE={self.mode!r}")

        # never wipe the batch: the single best row always survives
        best = torch.argmax(confidence)
        mask[best] = True

        # hard budget cap -- highest confidence wins the contested slots
        kept = int(mask.sum().item())
        kept_before_cap = kept
        if kept > max_rows:
            conf_masked = confidence.clone()
            conf_masked[~mask] = float("-inf")
            keep_idx = torch.topk(conf_masked, max_rows).indices
            mask = torch.zeros(n, dtype=torch.bool, device=confidence.device)
            mask[keep_idx] = True
            kept = max_rows

        # Priority 2 (echo_full only): spend leftover slack on WIDTH -- revive
        # the highest-confidence rows that tau_d just cut, rather than letting
        # the surplus sit unused this step or roll over silently to depth
        # extension for the existing survivors alone.
        #
        # Sync-free by construction: an earlier version located cut rows via
        # `(~mask).nonzero()`, whose output shape is data-dependent and forces
        # a GPU->CPU sync -- the same class of bug (#4/#5) fixed in the
        # original gate implementation, reintroduced here. This version masks
        # already-kept rows to -inf and takes a single FIXED-SIZE topk over
        # the whole row vector, which is JIT-shape-stable and needs no sync.
        # Equivalent selection: kept rows can never win the topk (they're
        # -inf), so the result is exactly the top-`slack` rows among the ones
        # tau_d cut, same as the index-gather version, at lower dispatch cost.
        if self.mode in ("echo_full", "echo_dense", "priced_scaled_full", "entropy_v3", "entropy_v6", "entropy_v8", "entropy_v10", "entropy_gate", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6") and kept < max_rows:
            slack = max_rows - kept
            # `step_revival_cap` here carries K_max (the call's ORIGINAL
            # full budget pool, batch*budget_depth), not a per-step or
            # remaining-budget quantity -- caller-computed once and passed
            # unchanged at every depth (see the worker's call site comment).
            # Revival's real cap is `echo_revival_budget_frac * K_max` spent
            # CUMULATIVELY across the whole call, tracked via
            # `self._revival_spent_this_call` (the worker resets this to 0
            # once per draft call -- see that reset's comment for why a
            # per-step division of the pool doesn't work at budget_depth
            # values large relative to batch size: it never actually
            # constrains anything, confirmed empirically). Falls back to
            # the OLD unbounded `min(slack, n)` when K_max isn't provided,
            # so any caller that hasn't been updated to pass it keeps prior
            # behavior -- opt-in, not a silent behavior change.
            _revival_n = min(slack, n)
            if step_revival_cap is not None:
                _echo_revival_budget = int(self.echo_revival_budget_frac * step_revival_cap)
                _echo_revival_remaining = max(_echo_revival_budget - self._revival_spent_this_call, 0)
                _revival_n = min(_revival_n, _echo_revival_remaining)
            revival_scores = confidence.masked_fill(mask, float("-inf"))
            revive_idx = torch.topk(revival_scores, _revival_n).indices
            mask[revive_idx] = True
            if step_revival_cap is not None:
                self._revival_spent_this_call += _revival_n
        elif self.mode == "priced_v2" and kept < max_rows:
            # Fix 2: only spend part of the freed slack on width this step --
            # the rest rolls over to depth extension for survivors (Priority
            # 1's default), instead of unconditionally maxing out width like
            # priced_scaled_full does every step.
            slack = max_rows - kept
            revive_budget = int(slack * self.revival_frac)
            if revive_budget > 0:
                # Fix 1: a cut row only comes back if it clears a stricter
                # revival floor -- hopeless rows (below the selection floor
                # AND below this bar) stay cut no matter how much slack is
                # free, so revival can no longer override the floor's
                # judgment the way it does for priced_scaled_full.
                revival_floor = self.revival_scale * _tau_at(self.tau, depth)
                eligible = (~mask) & (confidence > revival_floor)
                revival_scores = confidence.masked_fill(~eligible, float("-inf"))
                take = min(revive_budget, int(eligible.sum().item()))
                if take > 0:
                    revive_idx = torch.topk(revival_scores, take).indices
                    mask[revive_idx] = True

        if _DEBUG_STATS_ON:
            kept_final = int(mask.sum().item())
            _record_debug(self.mode, depth, n, max_rows, kept_before_cap, kept_final)

        return mask
