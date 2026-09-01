# Per-Model Entropy Calibration Method

Several gate modes (`entropy_v5`, `entropy_v6`, `entropy_gate`, `entropy_gate_v4`,
`entropy_gate_v5`, `entropy_gate_v6`) key their behavior off a reference
entropy value (`entropy_v6_h_ref`, reused across all of these modes — there
is no separate `entropy_gate_v5_h_ref` field) or an entropy cutoff
(`entropy_gate_h_cutoff`). Both are **draft-model-specific constants**, not
universal ones: different EAGLE3 draft models produce different baseline
entropy distributions over their own top-k logits, and reusing one model's
calibration on another model's drafter silently biases the gate. This was
confirmed directly — reusing Qwen3-8B's `h_ref=1.372` on the DeepSeek
draft model made nearly every batch look "above reference," pushing the
gate toward its shallow/width-favoring branch far more than intended (see
`entropy_v6_h_ref`'s docstring in `sglang_budget_gate.py`), and the same
mismatch was found again for Qwen3-32B during this session (below).

**Rule of thumb: any new (base model, draft model) pairing needs its own
calibration before `entropy_v6_h_ref`-family modes are measured on it.**
Skipping this doesn't crash anything — it just means the gate is scaling
budget_depth off a hardcoded number that describes a different model's
uncertainty distribution.

## What gets measured

The gate reads two different entropy statistics depending on the call site,
and it matters which one you calibrate against:

- **`h_mean`** (per-request): a running average of top-k-restricted Shannon
  entropy (nats) accumulated over an entire request's decode. This is what
  the *existing* calibration comments in the code describe ("median h_mean,
  results/feature_log_uniform.jsonl").
- **`batch_h_mean`** (per-step): the ACTIVE BATCH's mean depth-0 entropy,
  computed fresh at the start of each draft call, BEFORE any gating narrows
  the batch. This is the value actually passed into
  `effective_budget_depth(kv_occupancy, batch_h_mean)` — the real
  consumption point for `entropy_v6_h_ref` in `entropy_v6`/`entropy_gate*`
  modes (see `eagle_worker_v2.patched.py`: `_batch_h_mean =
  float(_row_h.mean().item())`).

These are NOT the same number and should not be conflated: `h_mean` is a
cumulative per-request average across all decode depths; `batch_h_mean` is
a single depth-0 snapshot averaged across whatever rows are active in the
current batch. On Qwen3-32B (below) their medians differed by ~0.66 nats.
Existing calibrated constants in this codebase (`entropy_v6_h_ref=1.372`
etc.) follow the `h_mean` convention, per their own docstrings — so new
calibrations should stay consistent with that convention unless you're
deliberately introducing a `batch_h_mean`-calibrated variant and naming it
distinctly.

## Step-by-step procedure

1. **Enable feature logging on the target server.**
   `_feature_log_on` in `eagle_worker_v2.patched.py` is a sentinel-FILE
   check (`os.path.exists(_feature_log_sentinel)`), not an env var — env
   vars set before server launch do not reliably reach the SGLang
   scheduler subprocess (confirmed repeatedly in this project: `HF_HOME`,
   `ECHO_TRUNC_DEBUG`, and `FEATURE_LOG` itself all failed this way; each
   time confirmed via `/proc/<scheduler_pid>/environ` showing the var
   present in the launcher process but absent from the scheduler). Create
   the sentinel file before or after server start — it's checked live,
   every call:
   ```
   touch /home/ubuntu/sglang_work/feature_log.enable
   ```
   `FEATURE_LOG_PATH` (which output file to write) IS still read via
   `os.environ.get` at import time, so it DOES need to be exported inline
   in the exact command that launches the server (same rule as `HF_TOKEN`
   elsewhere in this project) if you want a non-default path — otherwise
   it silently falls back to `/home/ubuntu/sglang_work/feature_log.jsonl`.

2. **Set the control file to `mode: uniform`.**
   Calibration data must come from ungated decoding — any tau-threshold or
   entropy-based gate already in effect would bias which rows/steps get
   observed (the same reason the original 1.372 calibration doc explicitly
   notes "mode=uniform to avoid gate-selection bias"). Write directly to
   the control file the worker polls:
   ```python
   json.dump({"tau": "0:0.725,2:0.124,4:0.011", "mvss_quantile": 0.5,
              "tau_floor": 0.02, "floor_scale": 0.05,
              "mode": "uniform", "budget_depth": 8},
             open("/home/ubuntu/sglang_work/budget_control.json.tmp", "w"))
   os.replace(...)   # atomic swap, matches every smoke script's _write()
   ```

3. **Fire real traffic at real concurrency.**
   Use actual concurrent batches (`asyncio.gather` over N requests at
   once), not serial single requests — `batch_h_mean` is only meaningful
   as a genuine multi-row statistic. A calibration run made of sequential
   single-request calls collapses `batch_h_mean` to a degenerate per-row
   value (confirmed directly this session: median `batch_h_mean` swung
   from 1.05 under serial single-request firing to 1.08 under real N=16
   concurrent batches — a real but far smaller effect than a truly
   degenerate reading, but still enough to avoid). Match the batch size
   your target gate modes actually run at (this project's default is
   N=16 concurrent for the original calibration; N-scaling scripts use
   smaller concurrent subsets of the same groups).

   Mix datasets (HumanEval, GSM8K, Alpaca, etc.) rather than calibrating
   against one task type, so the reference value isn't biased toward one
   domain's entropy profile. The original 1.372 calibration used n=14738
   decode steps; this session's Qwen3-32B recalibration used n=6953 steps
   across 3 datasets (240 real concurrent requests, N=16 batches) — same
   order of magnitude, same multi-dataset mixing.

4. **Aggregate and take the median.**
   Read every JSONL line where `mode == "uniform"`, pull out `h_mean` (or
   `batch_h_mean`, per which convention you're calibrating), and take the
   median across all logged steps — not the mean, which the original
   calibration comments explicitly call out as being pulled toward one
   tail by skew. Report percentiles (p10/p25/p50/p75/p90) alongside the
   median so an outlier-sensitivity check is possible without re-running.

5. **A held-open file handle survives `rm -f`.**
   If you delete and recreate the log file mid-session to isolate a later
   capture from an earlier one, the scheduler process (which opened the
   file once and cached the handle in `_feature_log_fh`) keeps writing to
   the now-unlinked inode — invisible to `ls`/`cat` at that path, but
   still recoverable via `cp /proc/<scheduler_pid>/fd/<fd_num>
   recovered.jsonl` (find the right fd via `ls -la
   /proc/<pid>/fd/ | grep deleted`). Simpler: don't delete the log file
   between captures — track the line count before a new capture and only
   read the lines appended after it (`tail -n +<N+1>`).

## Worked example: Qwen3-32B (this session, 2026-08-28)

- Draft model: `AngelSlim/Qwen3-32B_eagle3`.
- Enabled `_feature_log_on`'s sentinel file; found `FEATURE_LOG_PATH` also
  didn't reach the scheduler subprocess the same way, and initially lost
  a capture to the deleted-fd issue above (recovered via `/proc/<pid>/fd`).
- Ran n=240 real N=16-concurrent uniform-mode requests across
  HumanEval/GSM8K/Alpaca (5 rounds × 16 concurrent × 3 datasets), MT=64,
  temperature=0.
- Result: n=6953 logged decode steps.
  - `h_mean`: median **1.7446** (mean 1.6838, stdev 0.2562), vs Qwen3-8B's
    stored 1.372 — a +27% difference, consistent in direction and rough
    magnitude with the codebase's own prior DeepSeek finding (1.737 vs
    1.372).
  - `batch_h_mean`: median 1.0808 (mean 1.0759, stdev 0.2405) — reported
    for completeness; not used as the calibrated constant, to stay
    consistent with the existing `h_mean`-based convention documented on
    `entropy_v6_h_ref`/`entropy_v5_h_ref`.
- New value wired in as a smoke-test arm (`entropy_gate_v5_2` in
  `/workspace/.cache/smoke_v5_vs_v5_2.py`) using `entropy_v6_h_ref=1.7446`
  in the control-file payload — no code change was required, since
  `entropy_v6_h_ref` is already a runtime-configurable `BudgetGate`
  dataclass field, not a hardcoded constant.
- Smoke test (N=4 concurrent, 3 datasets, NPASS=3 median) found
  `entropy_gate_v5` (uncalibrated, h_ref=1.372) and `entropy_gate_v5_2`
  (calibrated, h_ref=1.7446) statistically indistinguishable at this batch
  size — MAT identical on HumanEval/Alpaca, within noise on GSM8K. Likely
  explanation: at N=4, `effective_budget_depth`'s scale factor is clamped
  to `[entropy_v6_depth_min_scale, entropy_v6_depth_max_scale] =
  [0.6, 1.5]`, and the ~0.37-nat shift in reference point may not be large
  enough relative to `batch_h_mean`'s own spread at this batch size to move
  which clamp bound (if any) is hit. Worth re-testing at larger N (e.g.
  N=16, matching the original calibration's own batch size) where
  `batch_h_mean` has more room to vary around the reference point before
  concluding the recalibration is inert rather than just untested at scale.

## Open items

- `entropy_gate_h_cutoff=1.35` (the bypass entry/exit threshold, distinct
  from `entropy_v6_h_ref`) has NOT been recalibrated for Qwen3-32B in this
  session — it was calibrated against a real no-spec-server throughput
  comparison for a different model (see that field's docstring), and that
  comparison has not been redone here. Any `entropy_gate*` arm's bypass
  behavior on Qwen3-32B is still running on an uncalibrated cutoff.
- `entropy_gate_v3_h_cutoff` (the PER-ROW variant, calibrated separately
  from the batch-mean cutoff per its own docstring) is likewise
  Qwen3-8B/Llama-specific and unexamined for Qwen3-32B.
