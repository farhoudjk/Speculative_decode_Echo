# Wiring the gate into SGLang

`sglang_budget_gate.py` is a standalone policy module (`BudgetGate`). It is
not imported by stock SGLang — it's wired in via a patched copy of
`sglang/srt/speculative/eagle_worker_v2.py` (included here as
`eagle_worker_v2.patched.py`), which calls into the gate at each draft-tree
depth during EAGLE3 speculative decoding.

## Setup

1. `pip install sglang==0.5.16` (see repo-root `requirements.txt` for the
   full pinned environment; developed against torch 2.11.0 / Python 3.12.3).
2. Replace the installed package's copy of the worker file with the patched
   one:
   ```bash
   SGLANG_PKG=$(python -c "import sglang, os; print(os.path.dirname(sglang.__file__))")
   cp eagle_worker_v2.patched.py "$SGLANG_PKG/srt/speculative/eagle_worker_v2.py"
   ```
3. Put `sglang_budget_gate.py` on a path the patched worker can import from.
   The patched file currently hardcodes:
   ```python
   sys.path.insert(0, '/home/farhoud/sglang_work/mvss_ext')
   ```
   Either recreate that exact path, or edit the `_mvss_sys.path.insert(...)`
   lines in `eagle_worker_v2.patched.py` (search for `mvss_ext`) to point at
   wherever you place `sglang_budget_gate.py` on the new machine.

## Runtime control

The active policy is read from a JSON control file, hot-reloaded on file
mtime change (no server restart needed to switch arms). Default path:
`/home/farhoud/sglang_work/budget_control.json` — also hardcoded in the
patched worker (`_budget_ctrl_path` near the top); repoint it the same way
as the sys.path line above if using a different location.

Example control file (one of the arms used throughout the sweeps):

```json
{"mode": "priced_scaled_full", "budget_depth": 4, "tau": "0:0.725,2:0.124,4:0.011",
 "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05}
```

Valid `mode` values: `uniform`, `echo_calibrated` (paper-faithful sparse
tau, Priority-1 only), `echo_full` (+ Priority-2 sync-free revival),
`priced_best` (flat floor, no revival), `priced_scaled` (depth-shaped
floor), `priced_scaled_full` (depth-shaped floor + revival). See the
docstring at the top of `sglang_budget_gate.py` for the full policy
rationale.

## Optional: real gate-decision instrumentation

Set `GATE_DEBUG_STATS=1` in the server's environment to record real
per-depth, per-mode row-selection stats (`mask.sum()` before/after cap and
revival) to `GATE_DEBUG_STATS_PATH` (default
`/home/farhoud/sglang_work/gate_debug_stats.json`), flushed every 200 calls.
Off by default, zero overhead when unset. This is how the
`priced_scaled_full` vs `echo_full` byte-identical-selection finding in
`results/diagnostic_report.html` was proven — **do not** use the server's
own `meta_info.spec_num_proposed_drafts` / `spec_accept_rate` fields for
this purpose, they are a static formula from launch-time config
(`spec_verify_ct * (speculative_num_draft_tokens - 1)`), not a measurement
of actual gate behavior.
