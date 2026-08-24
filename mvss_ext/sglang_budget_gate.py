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
    tau: dict = field(default_factory=lambda: {0: 0.20, 2: 0.35, 4: 0.50})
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
    # throughput drops below bypass's), a fundamentally different question
    # from entropy_v6_h_ref (a centring/median constant) -- the two must
    # NOT be conflated, and empirically are NOT the same number. Measured,
    # not guessed: scripts/calibrate_entropy_gate_cutoff.py fired real
    # traffic at n=16 (matching the observed-motivation batch size) under
    # two separately-booted configs -- speculative_num_steps=8 (normal
    # spec, this repo's default) and speculative_num_steps=0 +
    # speculative_num_draft_tokens=1 (the existing SGLang static bypass,
    # TWO REAL BUGS found and fixed to make this combination even run --
    # see verify()'s draft_token_num fix and launch_server_llama31_spec0.sh
    # -- turned out to be untested upstream at topk>1) -- logging per-
    # DECODE-STEP (h_mean, elapsed_s, mean_accept_len) via STEP_TIME_LOG=1
    # in both. Raw per-step wall time never crosses (a spec step always
    # costs more wall-clock than a 1-token bypass step, at every h
    # measured: 42-87ms spec vs a flat ~27ms bypass) -- the real trade-off
    # is per-step THROUGHPUT (mean_accept_len / elapsed_s), since spec
    # steps accept MULTIPLE tokens per step where bypass accepts exactly 1.
    # bypass's measured throughput is ~h-independent (~36.4 tok/s flat,
    # 2048 steps, n=16) while spec's throughput falls monotonically with h
    # (from ~65-100 tok/s at low h down to ~25-35 tok/s at high h,
    # 1034 steps) -- crossing below bypass's flat baseline at h~=1.77-1.87.
    # 1.8222 (bin midpoint) is the calibrated default -- notably far above
    # entropy_v6_h_ref=1.372 (Qwen3's median) or this model's own median,
    # confirming h_cutoff and h_ref answer genuinely different questions as
    # the spec anticipated. MODEL/WORKLOAD-SPECIFIC: recalibrate via the
    # same script for any other model, topk, num_draft_tokens, or batch
    # size regime.
    entropy_gate_h_cutoff: float = 1.8222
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
    entropy_gate_bypass_enabled: bool = False
    # Strategy A (default, per explicit user instruction to implement this
    # first): on a bypassed step, still run the draft-extend forward pass
    # to absorb the target's hidden state and keep the draft model's KV
    # cache warm/non-stale, at the cost of one extra draft-extend forward
    # per bypassed step (~2ms per the spec's estimate). This is NOT new
    # code -- forward_batch_generation's existing speculative_num_steps==0
    # branch already does exactly this (the _draft_extend_for_decode call
    # at the bottom is unconditional on how verify_input was built), and
    # entropy_gate's bypass reuses that same unconditional call, so
    # warm_drafter_on_bypass=True requires no special-casing in the worker
    # -- it describes the ALREADY-CORRECT default behavior. Setting this
    # False would mean building Strategy B (skip draft-extend on bypass,
    # let draft KV go stale, accept a cold-recovery cost when re-entering
    # SPEC) -- NOT IMPLEMENTED. SGLang's own
    # SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND env flag is the closest
    # existing analog but is wired to the STATIC steps==0 config path, not
    # to entropy_gate's per-step dynamic decision; wiring entropy_gate to
    # honor False here (and hence Strategy B) is future work, only worth
    # doing if profiling shows Strategy A's warm-keeping cost dominates
    # (per the spec's own instruction: "Implement Strategy A first").
    entropy_gate_warm_drafter_on_bypass: bool = True
    # Hysteresis: if batch_h_mean oscillates around entropy_gate_h_cutoff,
    # the SPEC/BYPASS mode would flap every decode step. Disabled by
    # default (0 = no dwell requirement) per explicit user instruction
    # ("Ship it disabled by default; enable if flapping is observed in
    # logs.") -- NOT YET WIRED into the bypass decision itself (see
    # should_bypass_speculation()'s docstring); this field exists so the
    # knob is present in config/from_dict now, ready for a future pass that
    # actually measures flapping frequency in the field-log data before
    # deciding a dwell mechanism (min-steps-before-switch vs a dead-band of
    # two separate on/off thresholds) is worth the added statefulness.
    entropy_gate_bypass_dwell_steps: int = 0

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
            entropy_gate_h_cutoff=float(d.get("entropy_gate_h_cutoff", 1.8222)),
            entropy_gate_bypass_enabled=bool(d.get("entropy_gate_bypass_enabled", False)),
            entropy_gate_warm_drafter_on_bypass=bool(d.get("entropy_gate_warm_drafter_on_bypass", True)),
            entropy_gate_bypass_dwell_steps=int(d.get("entropy_gate_bypass_dwell_steps", 0)),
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
        if self.mode in ("entropy_v6", "entropy_v7", "entropy_gate") and batch_h_mean is not None:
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
        elif self.mode in ("echo_full", "entropy_v3", "entropy_v6", "entropy_v8", "entropy_v10", "entropy_gate"):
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
        if self.mode in ("echo_full", "echo_dense", "priced_scaled_full", "entropy_v3", "entropy_v6", "entropy_v8", "entropy_v10", "entropy_gate") and kept < max_rows:
            slack = max_rows - kept
            revival_scores = confidence.masked_fill(mask, float("-inf"))
            revive_idx = torch.topk(revival_scores, min(slack, n)).indices
            mask[revive_idx] = True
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
