# budget_gate internals

`sglang_budget_gate.py` is a standalone policy module (`BudgetGate`). It is
not imported by stock SGLang: it is wired in via a patched copy of
`sglang/srt/speculative/eagle_worker_v2.py` (included here as
`eagle_worker_v2.patched.py`), which calls into the gate at each draft-tree
depth during EAGLE3 speculative decoding.

This file documents the module directly. Most users should not need to read
it: the top-level CLI (`cli.py`) builds the control-file payloads and server
launch commands described below automatically for each of the seven
supported methods.

## Setup

1. `pip install sglang==0.5.16` (see repo-root `requirements.txt` for the
   full pinned environment).
2. Replace the installed package's copy of the worker file with the patched
   one:
   ```bash
   SGLANG_PKG=$(python -c "import sglang, os; print(os.path.dirname(sglang.__file__))")
   cp eagle_worker_v2.patched.py "$SGLANG_PKG/srt/speculative/eagle_worker_v2.py"
   ```
3. Put `sglang_budget_gate.py` on a path the patched worker can import from.
   The patched file inserts a fixed path onto `sys.path` (search for
   `budget_gate` in `eagle_worker_v2.patched.py`); edit those lines to point
   at wherever this repository lives on the target machine.

## Runtime control

The active policy is read from a JSON control file, hot-reloaded on file
mtime change (no server restart needed to switch modes). Default path:
`/home/ubuntu/sglang_work/budget_control.json`, overridable via the
`BUDGET_CONTROL_FILE` environment variable.

Example control file:

```json
{"mode": "entropy_gate_v5", "budget_depth": 8, "tau": "0:0.36,2:0.07,4:0.04",
 "mvss_quantile": 0.5, "tau_floor": 0.02, "floor_scale": 0.05,
 "entropy_gate_h_cutoff": 1.35, "entropy_v6_h_ref": 1.372,
 "entropy_gate_v5_exit_window": 4, "entropy_gate_bypass_enabled": true}
```

Every `mode` value the gate implements is a lower-level internal identifier.
The CLI's user-facing method names map onto these modes as follows:

| CLI method name | `mode` value |
|---|---|
| HEDGE | `entropy_gate_v5` |
| HEDGE-ExitEnt | `entropy_gate_v6` |
| HEDGE-NoHyst | `entropy_gate_v4` |
| HEDGE-Bypass | `entropy_gate` |
| Echo | `echo_full` |
| EAGLE3 | `uniform` |
| AdaEDL | `adaedl_chain` |

The gate module also contains additional `mode` values (`priced`,
`priced_v2`, `entropy_v1`-`v10`, `adaedl`, etc.) used internally by shared
plumbing or retained for backward compatibility with the control-file
schema; these are not exposed by the CLI and should not be selected
directly.

## Dynamic budget

`dynamic_budget` (default `false`) scales `budget_depth` down as KV cache
occupancy rises, instead of using a static `K_max = batch * budget_depth` at
every batch size. This knob is off by default and not used by any of the
seven CLI-exposed methods.

```json
{"mode": "priced_v2", "budget_depth": 4, "dynamic_budget": true,
 "kv_low": 0.30, "kv_high": 0.80, "depth_min_scale": 0.75}
```

- `kv_low`: KV occupancy at/below this uses the full `budget_depth`.
- `kv_high`: KV occupancy at/above this scales `budget_depth` down to
  `depth_min_scale * budget_depth`, with linear interpolation between the
  two thresholds.

## Optional: gate-decision instrumentation

Set `GATE_DEBUG_STATS=1` in the server's environment to record per-depth,
per-mode row-selection statistics (`mask.sum()` before/after cap and
revival) to `GATE_DEBUG_STATS_PATH` (default
`/home/ubuntu/sglang_work/gate_debug_stats.json`), flushed every 200 calls.
Off by default, zero overhead when unset. Do not use the server's own
`meta_info.spec_num_proposed_drafts` / `spec_accept_rate` fields as a proxy
for actual gate behavior: those are a static formula derived from
launch-time configuration (`spec_verify_ct * (speculative_num_draft_tokens
- 1)`), not a measurement of what the gate actually selected.
