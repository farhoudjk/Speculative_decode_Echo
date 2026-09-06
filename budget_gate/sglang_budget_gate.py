
from __future__ import annotations

import json as _json_dbg
import os
import threading as _threading_dbg
from dataclasses import dataclass, field

import torch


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

    out = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        d, t = part.split(":")
        out[int(d)] = float(t)
    return out


def _tau_at(tau: dict, depth: int) -> float:

    known = sorted(tau)
    if depth in tau:
        return tau[depth]
    prior = [d for d in known if d <= depth]
    return tau[prior[-1]] if prior else tau[known[0]]


@dataclass
class BudgetGate:
    mode: str = "uniform"
    budget_depth: float = 4.0


    tau: dict = field(default_factory=lambda: {0: 0.36, 2: 0.07, 4: 0.04})
    mvss_quantile: float = 0.5
    tau_floor: float = 0.02
    floor_scale: float = 0.05
    min_active: int = 1


    revival_scale: float = 0.10
    revival_frac: float = 0.5


    echo_revival_budget_frac: float = 0.25


    _revival_spent_this_call: int = field(default=0, repr=False)


    dynamic_budget: bool = False
    kv_low: float = 0.30
    kv_high: float = 0.80


    depth_min_scale: float = 0.75


    entropy_lambda: float = 0.20
    tau_ratio: float = 0.10


    entropy_score_floor: float = -1.5


    entropy_v3_h_threshold: float = 0.5
    entropy_v3_suppress_scale: float = 0.01


    entropy_v4_pmax_floor: float = 0.15


    entropy_v5_h_ref: float = 1.372
    entropy_v5_mult_min: float = 0.5
    entropy_v5_mult_max: float = 2.0
    entropy_v5_sensitivity: float = 0.5


    entropy_v6_h_ref: float = 1.372
    entropy_v6_depth_min_scale: float = 0.6
    entropy_v6_depth_max_scale: float = 1.5
    entropy_v6_sensitivity: float = 0.5


    entropy_v6_reversed: bool = False


    entropy_v8_low_cut: float = 1.428
    entropy_v8_high_cut: float = 1.607
    entropy_v8_bd_low: float = 9.0
    entropy_v8_bd_mid: float = 8.0
    entropy_v8_bd_high: float = 7.0


    entropy_v10_split: float = 1.5862
    entropy_v10_bd_low: float = 9.0
    entropy_v10_bd_high: float = 7.0


    entropy_gate_h_cutoff: float = 1.35


    entropy_gate_v3_h_cutoff: float = 1.958


    entropy_gate_bypass_enabled: bool = False


    entropy_gate_warm_drafter_on_bypass: bool = True


    entropy_gate_probe_interval: int = 4


    entropy_gate_bypass_dwell_steps: int = 0


    entropy_gate_bypass_dwell_steps_high: int = 4


    entropy_gate_dwell_h_threshold: float = 1.55


    entropy_gate_v2_min_kept_rows: int = 1


    entropy_gate_v4_h_cutoff: float = -1.0


    entropy_gate_v4_shrunk_depth: int = 2


    entropy_gate_v5_exit_window: int = 8


    entropy_gate_v5_exit_saturation: float = 0.75


    entropy_gate_v6_exit_window: int = 8


    adaedl_gamma: float = 0.2
    adaedl_depths: tuple = (2, 4, 6, 8)
    adaedl_alpha: float = 0.9
    adaedl_beta1: float = 0.5
    adaedl_beta2: float = 0.9
    adaedl_epsilon: float = 0.01


    adaedl_lambda_init: float = -1.0

    def _adaedl_effective_lambda_init(self) -> float:

        if self.adaedl_lambda_init is not None and self.adaedl_lambda_init >= 0.0:
            return float(self.adaedl_lambda_init)
        import math
        h_cutoff = self.entropy_gate_v4_effective_h_cutoff()
        return 1.0 - math.sqrt(max(0.0, self.adaedl_gamma * h_cutoff))

    def adaedl_score(self, h: float) -> float:

        import math
        return 1.0 - math.sqrt(self.adaedl_gamma * max(0.0, h))

    def adaedl_update_lambda(self, cur_lambda: float, realized_ar: float, running_ar: float) -> tuple:

        new_running_ar = self.adaedl_beta1 * running_ar + (1.0 - self.adaedl_beta1) * realized_ar
        if new_running_ar < self.adaedl_alpha:
            proposal = cur_lambda + self.adaedl_epsilon
        elif realized_ar < 1.0:
            proposal = cur_lambda - self.adaedl_epsilon
        else:
            proposal = cur_lambda
        new_lambda = self.adaedl_beta2 * cur_lambda + (1.0 - self.adaedl_beta2) * proposal


        new_lambda = max(0.0, min(1.0, new_lambda))
        return new_lambda, new_running_ar

    def should_shrink_adaedl(self, batch_h_mean: float | None, cur_lambda: float) -> bool:

        if self.mode != "adaedl" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return self.adaedl_score(batch_h_mean) < cur_lambda

    def should_grow_adaedl(self, batch_h_mean: float | None, cur_lambda: float) -> bool:

        if self.mode != "adaedl" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return self.adaedl_score(batch_h_mean) >= cur_lambda


    def should_continue_chain(self, h: "torch.Tensor", cur_lambda: float) -> "torch.Tensor":

        import torch
        if self.mode != "adaedl_chain" or not self.entropy_gate_bypass_enabled:
            return torch.ones_like(h, dtype=torch.bool)
        keep = self.adaedl_score_tensor(h) >= cur_lambda


        if not bool(keep.any()):
            keep = torch.zeros_like(keep)
            keep[torch.argmin(h)] = True
        return keep

    def adaedl_score_tensor(self, h: "torch.Tensor") -> "torch.Tensor":

        return 1.0 - (self.adaedl_gamma * h.clamp_min(0.0)).sqrt()

    def should_bypass_speculation(self, batch_h_mean: float | None) -> bool:

        if self.mode != "entropy_gate" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return batch_h_mean > self.entropy_gate_h_cutoff

    def select_kept_rows_by_entropy(self, row_h: "list[float] | None") -> "list[int] | None":

        if self.mode != "entropy_gate_v2" or not self.entropy_gate_bypass_enabled:
            return None


        return self._split_rows_by_entropy_cutoff(row_h, self.entropy_gate_h_cutoff)

    def _split_rows_by_entropy_cutoff(self, row_h: "list[float] | None",
                                      cutoff: float) -> "list[int] | None":

        if not row_h:
            return None
        kept = [i for i, h in enumerate(row_h) if h <= cutoff]
        floor = max(1, int(self.entropy_gate_v2_min_kept_rows))
        if len(kept) < floor:


            order = sorted(range(len(row_h)), key=lambda i: (row_h[i], i))
            kept = sorted(order[: min(floor, len(row_h))])
        if len(kept) == len(row_h):


            return None
        return kept

    def select_kept_rows_by_entropy_v3(self, row_h: "list[float] | None") -> "list[int] | None":

        if self.mode != "entropy_gate_v3" or not self.entropy_gate_bypass_enabled:
            return None


        return self._split_rows_by_entropy_cutoff(row_h, self.entropy_gate_v3_h_cutoff)

    def should_shrink_speculation(self, batch_h_mean: float | None) -> bool:

        if self.mode != "entropy_gate_v4" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return batch_h_mean > self.entropy_gate_v4_effective_h_cutoff()

    def entropy_gate_v4_effective_h_cutoff(self) -> float:

        if self.entropy_gate_v4_h_cutoff is not None and self.entropy_gate_v4_h_cutoff >= 0.0:
            return float(self.entropy_gate_v4_h_cutoff)
        return float(self.entropy_gate_h_cutoff)

    def entropy_gate_v5_shrunk_accept_ceiling(self) -> int:

        return max(1, int(self.entropy_gate_v4_shrunk_depth)) + 1

    def should_enter_shrink_v5(self, batch_h_mean: float | None) -> bool:

        if self.mode != "entropy_gate_v5" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return batch_h_mean > self.entropy_gate_v4_effective_h_cutoff()

    def should_exit_shrink_v5(self, accept_window: "list[float] | None") -> bool:

        if self.mode != "entropy_gate_v5" or not self.entropy_gate_bypass_enabled:
            return False
        window = max(1, int(self.entropy_gate_v5_exit_window))
        if not accept_window or len(accept_window) < window:
            return False
        recent = accept_window[-window:]
        return (sum(recent) / len(recent)) >= self.entropy_gate_v5_exit_saturation

    def should_enter_shrink_v6(self, batch_h_mean: float | None) -> bool:

        if self.mode != "entropy_gate_v6" or not self.entropy_gate_bypass_enabled or batch_h_mean is None:
            return False
        return batch_h_mean > self.entropy_gate_v4_effective_h_cutoff()

    def should_exit_shrink_v6(self, h_window: "list[float] | None") -> bool:

        if self.mode != "entropy_gate_v6" or not self.entropy_gate_bypass_enabled:
            return False
        window = max(1, int(self.entropy_gate_v6_exit_window))
        if not h_window or len(h_window) < window:
            return False
        recent = h_window[-window:]
        return (sum(recent) / len(recent)) < self.entropy_gate_v4_effective_h_cutoff()

    def effective_dwell_steps(self, batch_h_mean: float | None) -> int:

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
            adaedl_gamma=float(d.get("adaedl_gamma", 0.2)),
            adaedl_depths=tuple(int(x) for x in d.get("adaedl_depths", (2, 4, 6, 8))),
            adaedl_alpha=float(d.get("adaedl_alpha", 0.9)),
            adaedl_beta1=float(d.get("adaedl_beta1", 0.5)),
            adaedl_beta2=float(d.get("adaedl_beta2", 0.9)),
            adaedl_epsilon=float(d.get("adaedl_epsilon", 0.01)),
            adaedl_lambda_init=float(d.get("adaedl_lambda_init", -1.0)),
        )

    def effective_budget_depth(self, kv_occupancy: float | None, batch_h_mean: float | None = None) -> float:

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


            sign = -1.0 if self.entropy_v6_reversed else 1.0
            delta = sign * (self.entropy_v6_h_ref - batch_h_mean) * self.entropy_v6_sensitivity
            scale = 1.0 + delta
            scale = max(self.entropy_v6_depth_min_scale, min(self.entropy_v6_depth_max_scale, scale))
            return self.budget_depth * scale
        if self.mode in ("entropy_v8", "entropy_v9") and batch_h_mean is not None:


            if batch_h_mean < self.entropy_v8_low_cut:
                return self.entropy_v8_bd_low
            elif batch_h_mean < self.entropy_v8_high_cut:
                return self.entropy_v8_bd_mid
            else:
                return self.entropy_v8_bd_high
        if self.mode == "entropy_v10" and batch_h_mean is not None:


            if batch_h_mean < self.entropy_v10_split:
                return self.entropy_v10_bd_low
            else:
                return self.entropy_v10_bd_high
        return self.budget_depth

    def row_tau_mult(self, h0: torch.Tensor) -> torch.Tensor:

        delta = (h0 - self.entropy_v5_h_ref) * self.entropy_v5_sensitivity
        mult = 1.0 + delta
        return mult.clamp(self.entropy_v5_mult_min, self.entropy_v5_mult_max)

    def narrow_width(self, topk_p: torch.Tensor) -> torch.Tensor:

        p = topk_p.clamp_min(1e-30)
        p = p / p.sum(dim=-1, keepdim=True)
        h = -(p * p.log()).sum(dim=-1)
        confident = h < self.entropy_v3_h_threshold
        if not confident.any():
            return topk_p
        scale = torch.ones_like(topk_p)
        scale[confident, 1:] = self.entropy_v3_suppress_scale
        return topk_p * scale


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

        n = confidence.shape[0]

        if max_rows <= 0:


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

            mask = torch.ones(n, dtype=torch.bool, device=confidence.device)
        elif self.mode == "echo":

            if depth in self.tau:
                mask = confidence > self.tau[depth]
            else:
                mask = torch.ones(n, dtype=torch.bool, device=confidence.device)
        elif self.mode == "mvss":
            q = torch.quantile(confidence.float(), self.mvss_quantile)
            mask = confidence > q
        elif self.mode == "priced":


            mask = confidence > self.tau_floor
        elif self.mode == "priced_scaled":


            mask = confidence > (self.floor_scale * _tau_at(self.tau, depth))
        elif self.mode == "priced_scaled_full":


            mask = confidence > (self.floor_scale * _tau_at(self.tau, depth))
        elif self.mode == "priced_v2":


            mask = confidence > (self.floor_scale * _tau_at(self.tau, depth))
        elif self.mode in ("echo_full", "entropy_v3", "entropy_v6", "entropy_v8", "entropy_v10", "entropy_gate", "entropy_gate_v2", "entropy_gate_v3", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6", "adaedl"):


            if depth in self.tau:
                mask = confidence > self.tau[depth]
            else:
                mask = torch.ones(n, dtype=torch.bool, device=confidence.device)
        elif self.mode == "echo_dense":


            mask = confidence > _tau_at(self.tau, depth)
        elif self.mode == "entropy_v1":


            if entropy_sum is None or step_top1 is None:


                mask = confidence > 0
            else:
                d = depth + 1
                log_conf = torch.log(confidence.clamp_min(1e-30))
                score = (log_conf - self.entropy_lambda * entropy_sum) / d
                thresh = self.tau_ratio * step_top1.max()
                mask = step_top1 >= thresh


                confidence = score
        elif self.mode == "entropy_v2":


            if entropy_sum is None or step_top1 is None:
                mask = confidence > 0
            else:
                d = depth + 1
                log_conf = torch.log(confidence.clamp_min(1e-30))
                score = (log_conf - self.entropy_lambda * entropy_sum) / d
                mask = score > self.entropy_score_floor
                confidence = score
        elif self.mode == "entropy_v7":


            if entropy_sum is None or step_top1 is None:
                mask = confidence > 0
            else:
                d = depth + 1
                log_conf = torch.log(confidence.clamp_min(1e-30))
                score = (log_conf - self.entropy_lambda * entropy_sum) / d
                mask = score > self.entropy_score_floor
                confidence = score
        elif self.mode == "entropy_v9":


            if entropy_sum is None or step_top1 is None:
                mask = confidence > 0
            else:
                d = depth + 1
                log_conf = torch.log(confidence.clamp_min(1e-30))
                score = (log_conf - self.entropy_lambda * entropy_sum) / d
                mask = score > self.entropy_score_floor
                confidence = score
        elif self.mode == "entropy_v4":


            if step_top1 is None:
                mask = confidence > 0
            else:
                mask = step_top1 > self.entropy_v4_pmax_floor
        elif self.mode == "entropy_v5":


            base_tau = self.tau.get(depth)
            if base_tau is None:
                mask = torch.ones(n, dtype=torch.bool, device=confidence.device)
            elif row_tau_mult is None:
                mask = confidence > base_tau
            else:
                mask = confidence > (base_tau * row_tau_mult)
        else:
            raise ValueError(f"unknown BUDGET_GATE_MODE={self.mode!r}")


        best = torch.argmax(confidence)
        mask[best] = True


        kept = int(mask.sum().item())
        kept_before_cap = kept
        if kept > max_rows:
            conf_masked = confidence.clone()
            conf_masked[~mask] = float("-inf")
            keep_idx = torch.topk(conf_masked, max_rows).indices
            mask = torch.zeros(n, dtype=torch.bool, device=confidence.device)
            mask[keep_idx] = True
            kept = max_rows


        if self.mode in ("echo_full", "echo_dense", "priced_scaled_full", "entropy_v3", "entropy_v6", "entropy_v8", "entropy_v10", "entropy_gate", "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6", "adaedl") and kept < max_rows:
            slack = max_rows - kept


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


            slack = max_rows - kept
            revive_budget = int(slack * self.revival_frac)
            if revive_budget > 0:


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
