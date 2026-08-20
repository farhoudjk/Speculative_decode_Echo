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
floor), `priced_scaled_full` (depth-shaped floor + revival), `priced_v2`
(depth-shaped floor + confidence-gated, slack-capped revival -- see below).
See the docstring at the top of `sglang_budget_gate.py` for the full policy
rationale.

### `priced_v2`: revival that doesn't erase the floor

`results/diagnostic_report.html` showed `priced_scaled_full` collapsing
onto `echo_full`'s row selection: Priority-2 revival there is unconditional
(any cut row is backfilled the instant there's slack), and slack >= n
almost always at shallow depths, so the floor's selectivity never survives
to the final mask. `priced_v2` keeps `priced_scaled`'s initial floor but
changes revival:

- `revival_scale` (default 0.10, must be > `floor_scale`): a cut row is only
  revival-eligible if it clears `revival_scale * tau_at(depth)`. Rows below
  this stay cut regardless of slack. Swept in `scripts/diag_revival_sweep.py`
  (5-point grid at n=64/rate=8): 0.10 gave +2.05% throughput/+0.37% MAT vs
  echo_full, clearly the best point (0.20's original default was
  -0.25%/+0.51%). Validated across n=[64,128] x rate=[4,8,16]
  (`scripts/diag_revival_scale010_validate.py`): holds cleanly at n=64 (all
  3 rates positive) but does NOT fix priced_v2's n=128 sign-flip -- still
  -2.2% at rate=4/16, +2.9% at rate=8, essentially the same magnitude as the
  original revival_scale=0.20 sign-flip. Kept as the new default since it's
  a strict improvement with no regression found, but n=128 is still open.
- `revival_frac` (default 0.5): at most this fraction of freed slack is
  spent reviving width this step; the rest rolls over to depth extension
  for survivors next step instead.

`revival_frac=1.0` with a very low `revival_scale` approximates
`priced_scaled_full`; `revival_frac=0.0` is exactly `priced_scaled`.

### Dynamic budget: scale `budget_depth` by measured KV pressure (TESTED, REJECTED)

**Result: this made priced_v2 worse, not better. Left in the code (default
off) as a documented negative result, not a recommended knob.** Tested with
`scripts/diag_priced_v2_dynamic_budget.py` (n=[64,128] x rate=[4,8,16],
NPASS=5 medians): even after fixing the initial `depth_min_scale=0.5`
collapse (-12% to -16% MAT, see below) by raising it to 0.75, priced_v2_dyn
still lost to BOTH static priced_v2 and echo_full in every one of the 5
cells actually completed -- including n=64, where KV occupancy is low
enough (mean 0.21-0.25) that this knob should have been a near no-op. That
it hurt there too points at the mechanism being counterproductive for this
policy, not just mistuned: priced_v2's edge comes from its confidence-gated
revival doing useful work under exactly the KV pressure this knob throttles
it away from. Kept as a working example and cautionary result -- a
different design (e.g. scaling `revival_frac` specifically instead of the
whole `budget_depth` pool) is untried and may fare differently.

Orthogonal to `mode` -- applies to whichever policy is active. `K_max =
batch * budget_depth` is normally a single static constant regardless of
batch size or arrival rate. `results/regime_diag.json` (see
`scripts/regime_diag.py`) measured SM%, memory-controller%, and KV cache
occupancy across n=[32,64,128,256] x rate=[4,8,16]: SM utilization saturates
by n=64 and stays flat (94-98%) through n=256 -- this workload is
compute-bound almost everywhere in that range, so budget_depth's implicit
assumption of "spending spare compute" mostly doesn't hold past n~64. KV
occupancy, by contrast, climbs ~linearly with n (0.10 at n=32 to 0.96 at
n=256, rate=16) and is the resource with a real ceiling (pool exhaustion
forces eviction/preemption, not just a missed accept).

Enable with `"dynamic_budget": true` in the control file, plus optionally:

```json
{"mode": "priced_v2", "budget_depth": 4, "dynamic_budget": true,
 "kv_low": 0.30, "kv_high": 0.80, "depth_min_scale": 0.75}
```

- `kv_low` (default 0.30): KV occupancy at/below this uses the full
  `budget_depth` -- matches static behavior when the pool has slack.
- `kv_high` (default 0.80): KV occupancy at/above this scales
  `budget_depth` down to `depth_min_scale * budget_depth`.
- `depth_min_scale` (default 0.75): the floor on the scale-down. An earlier
  default of 0.5 let the average row survive only 2 of 8 draft steps under
  KV pressure (with `budget_depth=4`, `speculative_num_steps=8`) -- short of
  even the depth-2 tau checkpoint. Measured -10.6% to -15.8%
  throughput/MAT vs echo_full at n=128 (see
  `scripts/diag_priced_v2_dynamic_budget.py`), a severe regression, not a
  smaller edge. 0.75 keeps the floor at budget_depth=3 (of 8), still above
  the depth-2 checkpoint at maximum KV pressure -- unverified beyond that
  reasoning at time of writing, retest before trusting further.
- Linear interpolation between `kv_low` and `kv_high`.

KV occupancy is read once per `draft_forward` call (not per depth-step) from
`self.token_to_kv_pool_allocator.available_size()` / `.size` --
plain-Python-int free-list bookkeeping, no GPU->CPU sync, same sync-free
discipline as the rest of this patch. `dynamic_budget=false` (the default)
or an unavailable pool handle both fall back to the static `budget_depth`
exactly, so every existing arm's results are reproduced unchanged unless
explicitly opted in.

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
