import os
from dataclasses import dataclass, field

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SGLANG_WORK_DIR = os.environ.get("SGLANG_WORK_DIR", "/home/ubuntu/sglang_work")
BUDGET_CONTROL_FILE = os.path.join(SGLANG_WORK_DIR, "budget_control.json")
STEP_TIME_LOG_PATH = os.path.join(SGLANG_WORK_DIR, "step_time_log.jsonl")
STEP_TIME_LOG_SENTINEL = os.path.join(SGLANG_WORK_DIR, "step_time_log.enable")
CALIBRATION_FILE = os.path.join(REPO_ROOT, "config", "model_calibration.json")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 30000
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    model_path: str
    draft_model_path: str
    context_length: int = 4096
    calibrated: bool = False


MODELS = {
    "llama": ModelSpec(
        key="llama",
        display_name="Llama-3.1-8B-Instruct",
        model_path="meta-llama/Llama-3.1-8B-Instruct",
        draft_model_path="lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge",
        context_length=4096,
        calibrated=True,
    ),
    "qwen": ModelSpec(
        key="qwen",
        display_name="Qwen3-8B",
        model_path="Qwen/Qwen3-8B",
        draft_model_path="Tengyunw/qwen3_8b_eagle3",
        context_length=4096,
        calibrated=True,
    ),
    "deepseek": ModelSpec(
        key="deepseek",
        display_name="DeepSeek-R1-Distill-Llama-8B",
        model_path="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        draft_model_path="yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B",
        context_length=4096,
        calibrated=True,
    ),
    "qwen3_32b": ModelSpec(
        key="qwen3_32b",
        display_name="Qwen3-32B",
        model_path="Qwen/Qwen3-32B",
        draft_model_path="AngelSlim/Qwen3-32B_eagle3",
        context_length=4096,
        calibrated=False,
    ),
    "llama33_70b": ModelSpec(
        key="llama33_70b",
        display_name="Llama-3.3-70B-Instruct",
        model_path="meta-llama/Llama-3.3-70B-Instruct",
        draft_model_path="lmsys/sglang-EAGLE3-LLaMA3.3-Instruct-70B",
        context_length=4096,
        calibrated=False,
    ),
}

MODEL_ORDER = ["llama", "qwen", "deepseek", "qwen3_32b", "llama33_70b"]

DATASETS = {
    "humaneval": "prompts_humaneval.json",
    "gsm8k": "prompts_gsm8k.json",
    "alpaca": "prompts_alpaca.json",
    "cnn_dailymail": "prompts_cnn_dailymail.json",
    "mtbench": "prompts_mtbench.json",
}

DATASET_ORDER = ["humaneval", "gsm8k", "alpaca", "cnn_dailymail", "mtbench"]
DATASET_DISPLAY = {
    "humaneval": "HumanEval",
    "gsm8k": "GSM8K",
    "alpaca": "Alpaca",
    "cnn_dailymail": "CNN/DailyMail",
    "mtbench": "MTBench",
}

BATCH_SIZES = [1, 8, 16, 32, 64, 128, 256]

METHOD_ORDER = [
    "hedge",
    "hedge_exit_ent",
    "hedge_no_hyst",
    "hedge_bypass",
    "echo",
    "eagle3",
    "adaedl",
]

METHOD_DISPLAY = {
    "hedge": "HEDGE",
    "hedge_exit_ent": "HEDGE-ExitEnt",
    "hedge_no_hyst": "HEDGE-NoHyst",
    "hedge_bypass": "HEDGE-Bypass",
    "echo": "Echo",
    "eagle3": "EAGLE3",
    "adaedl": "AdaEDL",
}

METHOD_DESCRIPTION = {
    "hedge": "Entropy-gated adaptive tree-depth selection with hysteresis (main method)",
    "hedge_exit_ent": "HEDGE variant using an entropy-based exit signal in place of the step-count exit window",
    "hedge_no_hyst": "HEDGE without the hysteresis/dwell mechanism on the bypass transition",
    "hedge_bypass": "Entropy-triggered bypass to a shallow draft tree without HEDGE's depth-scaling policy",
    "echo": "Fixed-depth tree with budgeted row-survival scheduling and slack-based revival",
    "eagle3": "Plain EAGLE3 with a real fixed-depth draft tree and no gating",
    "adaedl": "Faithful reimplementation of AdaEDL (Agrawal et al. 2024) as a topk=1 draft chain with per-token entropy-based early stopping",
}

REQUIRES_CALIBRATION = {"hedge", "hedge_exit_ent", "hedge_no_hyst", "hedge_bypass"}

ADAEDL_TOPK = 1
ADAEDL_NUM_STEPS = 8
ADAEDL_NUM_DRAFT_TOKENS = 9
DEFAULT_TOPK = 8

MEM_FRACTION_BY_BATCH = [
    (32, 0.85),
    (64, 0.80),
    (128, 0.75),
    (256, 0.70),
]


def mem_fraction_static(batch_size: int) -> float:
    for threshold, frac in MEM_FRACTION_BY_BATCH:
        if batch_size <= threshold:
            return frac
    return MEM_FRACTION_BY_BATCH[-1][1]


GROUPS_PASSES_BY_BATCH = {
    1: (5, 3),
    8: (5, 3),
    16: (5, 3),
    32: (5, 3),
    64: (5, 3),
    128: (1, 1),
    256: (1, 1),
}


def default_groups_passes(batch_size: int):
    return GROUPS_PASSES_BY_BATCH.get(batch_size, (1, 1))


MAX_NEW_TOKENS_BY_BATCH = {
    1: 1024,
    8: 1024,
    16: 256,
    32: 256,
    64: 256,
    128: 256,
    256: 128,
}


def default_max_new_tokens(batch_size: int) -> int:
    return MAX_NEW_TOKENS_BY_BATCH.get(batch_size, 256)


V6_BY_MODEL_DEFAULT = {
    "llama": {
        "entropy_v6_h_ref": 1.372,
        "entropy_v6_sensitivity": 0.5,
        "entropy_v6_depth_min_scale": 0.6,
        "entropy_v6_depth_max_scale": 1.5,
    },
    "qwen": {
        "entropy_v6_h_ref": 1.372,
        "entropy_v6_sensitivity": 0.5,
        "entropy_v6_depth_min_scale": 0.6,
        "entropy_v6_depth_max_scale": 1.5,
    },
    "deepseek": {
        "entropy_v6_h_ref": 1.737,
        "entropy_v6_sensitivity": 0.5,
        "entropy_v6_depth_min_scale": 0.6,
        "entropy_v6_depth_max_scale": 1.5,
    },
}

H_CUTOFF_BY_MODEL_DEFAULT = {
    "llama": 1.35,
    "qwen": 1.35,
    "deepseek": 1.3,
}

BASE_TAU = "0:0.36,2:0.07,4:0.04"
BASE_GATE_CONFIG = {
    "tau": BASE_TAU,
    "mvss_quantile": 0.5,
    "tau_floor": 0.02,
    "floor_scale": 0.05,
    "min_active": 0,
}

ADAEDL_CONFIG_DEFAULTS = {
    "adaedl_gamma": 0.2,
    "adaedl_alpha": 0.9,
    "adaedl_beta1": 0.5,
    "adaedl_beta2": 0.9,
    "adaedl_epsilon": 0.01,
    "adaedl_lambda_init": -1.0,
}
