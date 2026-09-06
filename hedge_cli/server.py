import os
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error

from . import registry
from . import gate_config


class ServerHandle:
    def __init__(self, process, group_key, model_key, method, budget_depth, batch_size, dry_run=False,
                 log_path=None):
        self.process = process
        self.group_key = group_key
        self.model_key = model_key
        self.method = method
        self.budget_depth = budget_depth
        self.batch_size = batch_size
        self.dry_run = dry_run
        self.log_path = log_path

    def log_tail(self, n_lines=40):
        if self.log_path is None or not os.path.exists(self.log_path):
            return ""
        with open(self.log_path, "r", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n_lines:])

    def is_running(self):
        if self.dry_run:
            return True
        return self.process is not None and self.process.poll() is None


def build_launch_command(model_key, method, budget_depth, batch_size, extra_env=None):
    model = registry.MODELS[model_key]
    spec = gate_config.speculative_args_for_method(method, budget_depth)
    mem_fraction = registry.mem_fraction_static(batch_size)

    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", model.model_path,
        "--speculative-algorithm", "EAGLE3",
        "--speculative-draft-model-path", model.draft_model_path,
        "--speculative-num-steps", str(spec["speculative_num_steps"]),
        "--speculative-eagle-topk", str(spec["speculative_eagle_topk"]),
        "--speculative-num-draft-tokens", str(spec["speculative_num_draft_tokens"]),
        "--context-length", str(model.context_length),
        "--disable-cuda-graph",
        "--attention-backend", "triton",
        "--speculative-draft-attention-backend", "triton",
        "--dtype", "bfloat16",
        "--port", str(registry.SERVER_PORT),
        "--host", registry.SERVER_HOST,
        "--mem-fraction-static", str(mem_fraction),
        "--max-running-requests", "320",
        "--enable-metrics",
    ]

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if model.context_length > 2048:
        env["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"
    env["BUDGET_CONTROL_FILE"] = registry.BUDGET_CONTROL_FILE
    nvidia_lib_paths = _nvidia_lib_paths()
    if nvidia_lib_paths:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(nvidia_lib_paths + ([existing] if existing else []))
    if extra_env:
        env.update(extra_env)

    return cmd, env


def _nvidia_lib_paths():
    site_packages = os.path.join(os.path.dirname(os.path.dirname(sys.executable)),
                                  "lib", "python%d.%d" % sys.version_info[:2], "site-packages")
    nvidia_root = os.path.join(site_packages, "nvidia")
    if not os.path.isdir(nvidia_root):
        return []
    return sorted(
        os.path.join(nvidia_root, name, "lib")
        for name in os.listdir(nvidia_root)
        if os.path.isdir(os.path.join(nvidia_root, name, "lib"))
    )


def launch_server(model_key, method, budget_depth, batch_size, dry_run=False, extra_env=None):
    cmd, env = build_launch_command(model_key, method, budget_depth, batch_size, extra_env=extra_env)
    group_key = gate_config.server_group_key(method, budget_depth, model_key, batch_size)

    if dry_run:
        return ServerHandle(None, group_key, model_key, method, budget_depth, batch_size, dry_run=True), cmd, env

    os.makedirs(registry.SGLANG_WORK_DIR, exist_ok=True)
    log_path = os.path.join(registry.SGLANG_WORK_DIR, "server_last_launch.log")
    log_file = open(log_path, "w")
    process = subprocess.Popen(
        cmd, env=env,
        stdout=log_file, stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    log_file.close()
    return ServerHandle(process, group_key, model_key, method, budget_depth, batch_size,
                         log_path=log_path), cmd, env


def wait_for_health(timeout_s=1800, poll_interval_s=5.0, url=None, handle=None):
    url = url or f"{registry.SERVER_URL}/get_model_info"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if handle is not None and not handle.is_running():
            return False
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(poll_interval_s)
    return False


def shutdown_server(handle, timeout_s=30):
    if handle is None or handle.process is None:
        return
    if not handle.is_running():
        return
    try:
        os.killpg(os.getpgid(handle.process.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not handle.is_running():
            return
        time.sleep(1.0)
    try:
        os.killpg(os.getpgid(handle.process.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass


def gpu_memory_used_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return [float(x) for x in out.splitlines() if x.strip()]
    except Exception:
        return []


def wait_for_gpu_memory_freed(baseline_mb, tolerance_mb=512, timeout_s=60, poll_interval_s=2.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        current = gpu_memory_used_mb()
        if current and baseline_mb:
            if all(c <= b + tolerance_mb for c, b in zip(current, baseline_mb)):
                return True
        elif not current:
            return True
        time.sleep(poll_interval_s)
    return False


def is_compatible(handle, method, budget_depth, model_key, batch_size):
    if handle is None or not handle.is_running():
        return False
    target = gate_config.server_group_key(method, budget_depth, model_key, batch_size)
    return handle.group_key == target
