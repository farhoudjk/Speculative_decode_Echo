# Speculative Decode Echo

Draft-row scheduling policies for EAGLE3 speculative decoding in SGLang,
benchmarked on Qwen3-8B (+ `Tengyunw/qwen3_8b_eagle3` draft model). Compares
a family of "priced" (shadow-price budget) gates against ECHO-paper-style
gates (`echo_calibrated`, `echo_full`) and a `uniform` no-scheduling
baseline, across 3 datasets (gsm8k, alpaca, humaneval) and 5 batch sizes
(1, 32, 64, 128, 256).

Developed and run so far on a local WSL2 + single RTX A6000 machine. This
repo exists to reproduce the same experiments on a clean Linux box (e.g. an
EC2 L40s instance) to rule out WSL2/GPU-scheduling contention as a
confound — see "Known issue" below.

## Layout

- `mvss_ext/sglang_budget_gate.py` — the gate implementation (`BudgetGate`),
  all policy modes, optional real-instrumentation hook. Start here.
- `mvss_ext/eagle_worker_v2.patched.py` — patched copy of SGLang's
  `srt/speculative/eagle_worker_v2.py` that calls into the gate. See
  `mvss_ext/README.md` for exact wiring/install steps.
- `launch_server.sh` — exact server launch command used for every result in
  this repo.
- `scripts/` — benchmark runners:
  - `full_sweep_datasets.py`, `full_sweep_resume_humaneval.py`,
    `sweep_n128_256_7pass.py` — the full 3-dataset x 5-batch-size x 6-arm
    sweep (async aiohttp, interleaved arm order, warmup + cache flush per
    cell).
  - `diag_priced_scaled_full_vs_echo_full.py`, `diag_mt1024.py` — focused
    A/B diagnostic between the two closest arms, capturing per-request
    `meta_info`.
  - `real_kept_rows_test.py` — drives the `GATE_DEBUG_STATS=1`
    instrumentation described in `mvss_ext/README.md`.
  - `example_accept_rounds.py` — worked examples: per-round accept-count
    histograms + generated text for a few prompts, one arm at a time.
  - `dataset_diag.py`, `check_eos_256.py` — dataset token-length stats and
    empirical EOS/early-stop checks (used to size `max_new_tokens` fairly).
  - `parse_sweep_results.py` — merges raw sweep logs, drops outlier passes
    (median x [1/3, 3] per cell, min 2 kept), writes `results/sweep_results.json`.
- `prompts/` — the fixed prompt pools (same pool used by every arm at a
  given dataset/n, for a fair comparison).
- `results/` — parsed results (`sweep_results.json`, `gate_debug_*.json`)
  and two published-style HTML reports:
  - `sweep_report.html` — full sweep, all metrics, all arms, echo_full as
    baseline (% edge per arm per metric per batch size).
  - `diagnostic_report.html` — the priced_scaled_full vs echo_full deep
    dive (see below).

## Key finding so far

At `budget_depth=4`, `priced_scaled_full` and `echo_full` make **byte-identical
row-selection decisions** at every depth of the draft tree — proven via
direct gate instrumentation, not inferred from timing. Any throughput/
latency difference observed between them at this depth is not algorithmic.
Full writeup: `results/diagnostic_report.html`.

## Known issue this repo is meant to resolve

Wall-clock metrics (throughput, latency) at `n >= 128` show large per-pass
variance (CoV up to ~35%) traced to transient GPU-scheduling stalls in the
local WSL2 setup — confirmed policy-agnostic (hits random dataset/n/arm/pass
combos), but severe enough to flip the sign of a same-cell arm comparison
across independent reruns. MAT (mean accepted tokens/round) stays stable
throughout (<1-3% spread) and is the reliable metric; throughput/latency
comparisons need a native-Linux run (no WSL2 layer) to trust at face value.
That's the reason for this EC2 port.

## Running on EC2 (L40s)

1. Provision the instance, install CUDA/driver matching your torch build.
2. `pip install -r requirements.txt`.
3. Follow `mvss_ext/README.md` to wire the gate into SGLang.
4. `bash launch_server.sh` (adjust `--mem-fraction-static` /
   `--max-running-requests` for the L40s's 48GB VRAM if needed — these were
   tuned for a 48GB A6000, should transfer directly).
5. Point the scripts in `scripts/` at `http://127.0.0.1:30000` (default) and
   rerun the sweep / diagnostic scripts of interest.
6. Compare throughput/latency variance against the WSL2 numbers in
   `results/` — if CoV drops substantially on native Linux, that confirms
   the WSL2-contention diagnosis.
