from . import registry
from . import calibration


class CalibrationRequiredError(Exception):
    def __init__(self, model_key):
        self.model_key = model_key
        super().__init__(
            f"method requires entropy calibration for model '{model_key}', "
            f"none found in {registry.CALIBRATION_FILE}"
        )


def build_control_config(method, model_key, budget_depth):
    if method in registry.REQUIRES_CALIBRATION:
        cal = calibration.get_model_calibration(model_key)
        if cal is None:
            raise CalibrationRequiredError(model_key)
        h_cutoff = cal["entropy_gate_h_cutoff"]
        v6 = {
            "entropy_v6_h_ref": cal["entropy_v6_h_ref"],
            "entropy_v6_sensitivity": cal["entropy_v6_sensitivity"],
            "entropy_v6_depth_min_scale": cal["entropy_v6_depth_min_scale"],
            "entropy_v6_depth_max_scale": cal["entropy_v6_depth_max_scale"],
        }
    else:
        h_cutoff = None
        v6 = {}

    base = dict(registry.BASE_GATE_CONFIG)

    if method == "hedge":
        cfg = {
            **base, **v6,
            "mode": "entropy_gate_v5",
            "budget_depth": budget_depth,
            "entropy_gate_h_cutoff": h_cutoff,
            "entropy_gate_v4_h_cutoff": -1.0,
            "entropy_gate_v4_shrunk_depth": 2,
            "entropy_gate_v5_exit_window": 4,
            "entropy_gate_v5_exit_saturation": 0.75,
            "entropy_gate_bypass_enabled": True,
        }
    elif method == "hedge_exit_ent":
        cfg = {
            **base, **v6,
            "mode": "entropy_gate_v6",
            "budget_depth": budget_depth,
            "entropy_gate_h_cutoff": h_cutoff,
            "entropy_gate_v4_h_cutoff": -1.0,
            "entropy_gate_v4_shrunk_depth": 2,
            "entropy_gate_v6_exit_window": 8,
            "entropy_gate_bypass_enabled": True,
        }
    elif method == "hedge_no_hyst":
        cfg = {
            **base, **v6,
            "mode": "entropy_gate_v4",
            "budget_depth": budget_depth,
            "entropy_gate_h_cutoff": h_cutoff,
            "entropy_gate_v4_h_cutoff": -1.0,
            "entropy_gate_v4_shrunk_depth": 2,
            "entropy_gate_bypass_enabled": True,
        }
    elif method == "hedge_bypass":
        cfg = {
            **base, **v6,
            "mode": "entropy_gate",
            "budget_depth": budget_depth,
            "entropy_gate_h_cutoff": h_cutoff,
            "entropy_gate_bypass_enabled": True,
        }
    elif method == "echo":
        cfg = {**base, "mode": "echo_full", "budget_depth": 8}
    elif method == "eagle3":
        cfg = {**base, "mode": "uniform", "budget_depth": 8}
    elif method == "adaedl":
        h_cutoff_default = registry.H_CUTOFF_BY_MODEL_DEFAULT.get(model_key)
        cal = calibration.get_model_calibration(model_key)
        cutoff = cal["entropy_gate_h_cutoff"] if cal else h_cutoff_default
        cfg = {
            **base,
            "mode": "adaedl_chain",
            "budget_depth": 8,
            "entropy_gate_v4_h_cutoff": -1.0,
            "entropy_gate_bypass_enabled": True,
            **registry.ADAEDL_CONFIG_DEFAULTS,
        }
        if cutoff is not None:
            cfg["entropy_gate_h_cutoff"] = cutoff
    else:
        raise ValueError(f"unknown method {method!r}")

    return cfg


def uses_adaedl_topk(method):
    return method == "adaedl"


def speculative_args_for_method(method, budget_depth):
    if uses_adaedl_topk(method):
        return {
            "speculative_num_steps": registry.ADAEDL_NUM_STEPS,
            "speculative_eagle_topk": registry.ADAEDL_TOPK,
            "speculative_num_draft_tokens": registry.ADAEDL_NUM_DRAFT_TOKENS,
        }
    return {
        "speculative_num_steps": budget_depth,
        "speculative_eagle_topk": registry.DEFAULT_TOPK,
        "speculative_num_draft_tokens": budget_depth * registry.DEFAULT_TOPK,
    }


def server_group_key(method, budget_depth, model_key, batch_size):
    spec = speculative_args_for_method(method, budget_depth)
    return (
        model_key,
        spec["speculative_eagle_topk"],
        spec["speculative_num_steps"],
        spec["speculative_num_draft_tokens"],
        registry.mem_fraction_static(batch_size),
    )
