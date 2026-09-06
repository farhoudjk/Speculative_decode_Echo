import json
import os
import statistics

from . import registry


def load_calibration_file():
    if not os.path.exists(registry.CALIBRATION_FILE):
        return {}
    with open(registry.CALIBRATION_FILE) as f:
        return json.load(f)


def save_calibration_file(data):
    os.makedirs(os.path.dirname(registry.CALIBRATION_FILE), exist_ok=True)
    tmp = registry.CALIBRATION_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    os.replace(tmp, registry.CALIBRATION_FILE)


def get_model_calibration(model_key):
    data = load_calibration_file()
    if model_key in data:
        entry = data[model_key]
        return {
            "entropy_gate_h_cutoff": entry["entropy_gate_h_cutoff"],
            "entropy_v6_h_ref": entry["entropy_v6_h_ref"],
            "entropy_v6_sensitivity": entry.get("entropy_v6_sensitivity", 0.5),
            "entropy_v6_depth_min_scale": entry.get("entropy_v6_depth_min_scale", 0.6),
            "entropy_v6_depth_max_scale": entry.get("entropy_v6_depth_max_scale", 1.5),
        }
    if model_key in registry.H_CUTOFF_BY_MODEL_DEFAULT and model_key in registry.V6_BY_MODEL_DEFAULT:
        v6 = registry.V6_BY_MODEL_DEFAULT[model_key]
        return {
            "entropy_gate_h_cutoff": registry.H_CUTOFF_BY_MODEL_DEFAULT[model_key],
            "entropy_v6_h_ref": v6["entropy_v6_h_ref"],
            "entropy_v6_sensitivity": v6["entropy_v6_sensitivity"],
            "entropy_v6_depth_min_scale": v6["entropy_v6_depth_min_scale"],
            "entropy_v6_depth_max_scale": v6["entropy_v6_depth_max_scale"],
        }
    return None


def has_calibration(model_key):
    return get_model_calibration(model_key) is not None


def record_calibration(model_key, entropy_gate_h_cutoff, entropy_v6_h_ref,
                        entropy_v6_sensitivity=0.5, entropy_v6_depth_min_scale=0.6,
                        entropy_v6_depth_max_scale=1.5, notes=None, n_samples=None):
    data = load_calibration_file()
    data[model_key] = {
        "entropy_gate_h_cutoff": entropy_gate_h_cutoff,
        "entropy_v6_h_ref": entropy_v6_h_ref,
        "entropy_v6_sensitivity": entropy_v6_sensitivity,
        "entropy_v6_depth_min_scale": entropy_v6_depth_min_scale,
        "entropy_v6_depth_max_scale": entropy_v6_depth_max_scale,
        "n_samples": n_samples,
        "notes": notes,
    }
    save_calibration_file(data)


def median_h_ref(h_values):
    return statistics.median(h_values) if h_values else None


def break_even_h_cutoff(candidate_cutoffs, throughput_by_cutoff):
    best = None
    best_tput = None
    for c in candidate_cutoffs:
        t = throughput_by_cutoff.get(c)
        if t is None:
            continue
        if best_tput is None or t > best_tput:
            best_tput = t
            best = c
    return best
