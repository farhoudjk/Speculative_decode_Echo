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

Every policy is additionally hard-capped: if more rows pass its rule than the
remaining budget allows, the highest-confidence rows win. That cap is what
makes the arms comparable -- equal compute, different distribution.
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
_DEBUG_STATS_PATH = os.environ.get("GATE_DEBUG_STATS_PATH", "/home/farhoud/sglang_work/gate_debug_stats.json")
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
    mode: str = "uniform"                 # uniform | echo | mvss | priced | priced_scaled | priced_scaled_full | echo_full | echo_dense
    budget_depth: float = 4.0             # K_max = batch * budget_depth
    tau: dict = field(default_factory=lambda: {0: 0.20, 2: 0.35, 4: 0.50})
    mvss_quantile: float = 0.5
    tau_floor: float = 0.02               # `priced`: absolute hopeless-row cutoff
    floor_scale: float = 0.05             # `priced_scaled`: floor = floor_scale * tau_at(depth)
    min_active: int = 1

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
        )

    # ------------------------------------------------------------------
    def select(self, depth: int, confidence: torch.Tensor, max_rows: int) -> torch.Tensor:
        """Return bool keep-mask over the currently-active rows.

        depth      : current draft step (0-based)
        confidence : (active_rows,) per-row cumulative path confidence
        max_rows   : hard cap from remaining budget; <=0 means budget exhausted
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
        elif self.mode == "echo_full":
            # Priority 1 (echo's rule) ...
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
        if self.mode in ("echo_full", "echo_dense", "priced_scaled_full") and kept < max_rows:
            slack = max_rows - kept
            revival_scores = confidence.masked_fill(mask, float("-inf"))
            revive_idx = torch.topk(revival_scores, min(slack, n)).indices
            mask[revive_idx] = True

        if _DEBUG_STATS_ON:
            kept_final = int(mask.sum().item())
            _record_debug(self.mode, depth, n, max_rows, kept_before_cap, kept_final)

        return mask
