# Setup and continuation guide for this repo

This repo studies `entropy_gate_v4`/`v5`/`v6` — three variants of an
entropy-based speculative-decoding gate for SGLang + EAGLE3, compared
against `echo_full` (a baseline row-budget policy) and genuine no-spec
decoding, on Llama-3.1-8B-Instruct and Qwen3-8B, across HumanEval/GSM8K/
Alpaca datasets and batch sizes N=1/4/8/16/20/24/32.

**Start here:** `results/entropy_gate_v4v5v6_report.html` — open it in a
browser. It's a self-contained interactive report (model selector, dataset
selector, batch-size tabs, throughput/e2e line charts, full data tables)
covering every result this repo has produced. `results/
consolidated_results_summary.json` has the same numbers in raw JSON if you
need to script against them.

## 1. Environment setup (do this first, in order)

```bash
pip install -r requirements.txt   # pinned versions incl. sglang==0.5.16
```

### Wire in the patched worker + policy module

`mvss_ext/sglang_budget_gate.py` defines the `BudgetGate` policy. It is
NOT imported by stock SGLang — it's wired in via a patched copy of
SGLang's own `eagle_worker_v2.py`.

```bash
SGLANG_PKG=$(python -c "import sglang, os; print(os.path.dirname(sglang.__file__))")
cp mvss_ext/eagle_worker_v2.patched.py "$SGLANG_PKG/srt/speculative/eagle_worker_v2.py"
```

**CRITICAL — hardcoded path, must fix on a new machine.**
`eagle_worker_v2.patched.py` has FOUR occurrences of:
```python
_mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/mvss_ext')
```
This is an absolute path baked in from the original development machine.
Before running anything:
- Either clone this repo to that EXACT path (`/home/ubuntu/projects/Speculative_decode_Echo`), OR
- `sed -i "s|/home/ubuntu/projects/Speculative_decode_Echo/mvss_ext|$(pwd)/mvss_ext|g" mvss_ext/eagle_worker_v2.patched.py` BEFORE copying it into the SGLang package, then re-copy.

You must re-copy `eagle_worker_v2.patched.py` into the SGLang package
every time you edit it locally — the installed copy is what the server
actually runs, not the repo file.

### Runtime control file paths

The patched worker reads a live-reloaded JSON control file and writes a
step-time log, both under `/home/ubuntu/sglang_work/` by default (hardcoded
default, overridable via env vars `BUDGET_CONTROL_FILE`, `STEP_TIME_LOG_PATH`).
Create that directory (or point the env vars elsewhere) before launching
the server:
```bash
mkdir -p /home/ubuntu/sglang_work
```

**Per-step instrumentation is OFF by default** and controlled by a
sentinel FILE, not an env var (env vars set before server launch do not
reliably reach the SGLang scheduler subprocess — this was root-caused
earlier in this project's history):
```bash
touch /home/ubuntu/sglang_work/step_time_log.enable
```
Do this before running any smoke script — the scripts read entropy/
shrunk-state diagnostics from this log. **Never delete or rename
`step_time_log.jsonl` while the server is running** — the worker holds an
open file handle; deleting it makes writes vanish into an unlinked inode
even though they appear to succeed. The smoke scripts all use a
line-offset pattern (`line_count()` before a measurement, `read_lines_from
(start_line)` after) specifically to avoid ever needing to touch this file.

## 2. Launching the server

Four launch scripts at repo root, one per (model, spec/no-spec) combo:

| Script | Model | Speculative? |
|---|---|---|
| `launch_server_llama31.sh` | Llama-3.1-8B-Instruct | Yes (EAGLE3) |
| `launch_server_llama31_nospec.sh` | Llama-3.1-8B-Instruct | No |
| `launch_server.sh` | Qwen3-8B | Yes (EAGLE3) |
| `launch_server_qwen3_8b_nospec.sh` | Qwen3-8B | No |

Only ONE of these should run at a time (they all bind port 30000). Always
check health before starting a measurement:
```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:30000/health   # expect 200
```
First boot can take 30s–150s (model + draft weight loading) — poll rather
than assume a fixed sleep is enough.

Swapping models/modes requires killing the current server and launching
the other script; wait for `/health` to return 200 before running anything.

## 3. Running an experiment

Every dataset/batch-size/model combination has its own script, e.g.
`scripts/smoke_10random_bins_v6_n8.py` (Llama, HumanEval, N=8) or
`scripts/smoke_qwen_gsm8k_n24.py` (Qwen, GSM8K, N=24). Naming convention:

- `smoke_10random_bins_v6*.py` — Llama, HumanEval
- `smoke_10random_bins_gsm8k*.py` — Llama, GSM8K
- `smoke_10random_bins_alpaca*.py` — Llama, Alpaca
- `smoke_10random_bins_cnn*.py` — Llama, CNN/DailyMail (built, largely UNRUN — see §6)
- `smoke_qwen_humaneval*.py` / `smoke_qwen_gsm8k*.py` / `smoke_qwen_alpaca*.py` / `smoke_qwen_cnn*.py` — same, Qwen

Each runs all 6 spec arms (`echo_full_bd8`, `echo_full_bd2`, `entropy_gate`,
`entropy_gate_v4`, `entropy_gate_v5`, `entropy_gate_v6`) against whichever
server is CURRENTLY RUNNING, across 10 (or 8, at N=20/24/32 — see below)
random prompt groups, NPASS=3 median per cell:

```bash
python3 scripts/smoke_10random_bins_v6_n8.py                # spec arms, against the spec server
python3 scripts/smoke_10random_bins_v6_n8.py --nospec       # nospec arm, against the nospec server
```

Output: `results/10randombins_{dataset}_n{N}_{spec,nospec}.json` (Llama)
or `results/10randombins_qwen_{dataset}_n{N}_{spec,nospec}.json` (Qwen).

### Group construction — read this before adding a new N

- N=1/4/8/16: all draw from the SAME 10 groups of 16 HumanEval/GSM8K/Alpaca
  prompts (`random.seed(101)`), just firing the first `N_CONCURRENT` of
  each 16-prompt group. This keeps prompt identity comparable across these
  four batch sizes — only concurrency changes.
- N=20/24: 20 and 24 exceed the 16-prompt group size, so these use FRESH
  10 groups of that size (still `seed(101)`, but re-shuffled at the larger
  group size — NOT a superset of the N≤16 groups).
- N=32: 256 prompts / 32 per group = only 8 non-overlapping groups fit (not
  10) — these scripts use `NUM_GROUPS = 8`. Expect a slightly noisier
  average than the 10-group batch sizes.
- `max_new_tokens`: 64 for HumanEval, 256 for GSM8K/Alpaca (chain-of-thought
  /instruction-following answers run longer than code completions).
  Keep this convention for any new dataset (CNN/MTBench included) unless
  you've checked actual completion lengths and have a reason to deviate.

### Retry-hardening — keep this pattern for any new script

Every N≥8 script wraps each arm's `measure()` call in a 3-attempt retry
on `aiohttp.ClientConnectionError` (5s backoff) and writes a full partial
results file to disk after EVERY group (not just at the end), so a crash
partway through a long sweep doesn't lose completed groups. The N=32
scripts additionally widen `flush_cache`'s own retry budget to ~120s (see
§5) because `flush_cache` can legitimately 400 for a sustained period at
that scale while previous requests drain. Carry both patterns forward into
any new dataset script — do not regress to the un-hardened version.

## 4. Aggregating results

There's no single canonical aggregation script — each was written ad hoc
per measurement round. The pattern (repeated ~15 times over this project;
copy it rather than search for a shared helper):

```python
import json, statistics
ARMS = ["echo_full_bd8", "echo_full_bd2", "entropy_gate",
        "entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"]

def avg_util(spec, arm_key, depth_full=8, depth_shrunk=2):
    tputs, e2es, mats, utils = [], [], [], []
    for gi, groupres in spec.items():
        r = groupres.get(arm_key)
        if not r or "error" in r:
            continue
        tputs.append(r["throughput"]); e2es.append(r["e2e_p50"] * 1000)
        if r.get("mat") is not None: mats.append(r["mat"])
        if arm_key in ("echo_full_bd8", "entropy_gate"):
            depth = depth_full
        elif arm_key == "echo_full_bd2":
            depth = depth_shrunk
        else:
            sf = r.get("shrunk_frac") or 0.0
            depth = sf * depth_shrunk + (1 - sf) * depth_full
        if r.get("mat") is not None and depth:
            utils.append(r["mat"] / depth)
    return {"tput": statistics.mean(tputs) if tputs else None,
            "e2e": statistics.mean(e2es) if e2es else None,
            "mat": statistics.mean(mats) if mats else None,
            "util": statistics.mean(utils) if utils else None}
```
`nospec` results are structured one level deeper — `raw["results"][gi]
["nospec"]` (not `raw["results"][gi]` directly like the spec arms).

**Utilization** = MAT / effective tree depth. For `echo_full_bd8`/
`entropy_gate`, effective depth is the static 8. For `echo_full_bd2`,
it's the static 2. For `v4`/`v5`/`v6`, it's blended by the arm's own
measured `shrunk_frac` (`shrunk_frac * 2 + (1 - shrunk_frac) * 8`).

## 5. Known issues — read before re-running or debugging

**N=32 + Alpaca (256-token completions) has an UNRESOLVED reliability
problem on BOTH models.** Across 3 separate full-sweep attempts (2 on
Llama, 1 on Qwen), 4 of 6 spec arms failed outright on a majority of their
8 attempted groups with `ServerDisconnectedError`s, even after widening
`flush_cache`'s retry budget to ~120s. `entropy_gate_v5` was the ONLY arm
to complete all 8 groups cleanly on every single attempt. Root cause was
NOT isolated: GPU utilization and memory stayed healthy throughout (ruling
out simple OOM/resource exhaustion), and the SPECIFIC arm that failed was
NOT consistent between attempts (e.g. `echo_full_bd8` succeeded on attempt
1 but failed on attempt 2's every group) — this points to some
load-dependent instability specific to this exact combination, not a fixed
bug in one mode. HumanEval and GSM8K were both rock-solid at N=32 on both
models (8/8 groups, zero errors) — so this is Alpaca/long-completion
specific, not a general N=32 problem. If you pick this up: get a genuine
server-side stack trace or profiler trace during a failure (the SGLang
scheduler log itself showed nothing more informative than "Cache not
flushed because there are pending requests" / 400 Bad Request — the
`#running-req` count during failures did NOT exceed 32, ruling out the
"stale overlapping batches" theory that explained an EARLIER, since-fixed
bug at this same batch size — see the `flush()` fix history in the smoke
scripts' comments for that separate, resolved issue).

**Never run two smoke scripts against the server at once.** They all share
`budget_control.json` for mode-switching and `step_time_log.jsonl` for
diagnostics — concurrent scripts corrupt both (confirmed once this project
via an orphaned background process; symptom was `shrunk`/`entropy` fields
appearing on `echo_full` arms that structurally shouldn't have them, and
`#running-req` exceeding the intended batch size). Always confirm `ps aux
| grep smoke_` is empty before launching a new measurement.

## 6. Datasets present but not (fully) measured yet

- **CNN/DailyMail** (`prompts/prompts_cnn_dailymail.json`, scripts
  `smoke_10random_bins_cnn_n{1,4,8,16,20,24}.py` / `smoke_qwen_cnn_n{...}.py`):
  scripts exist and are believed runnable (same pattern as the other
  datasets) but only ONE result file was ever produced
  (`results/10randombins_cnn_n1_spec.json`, from an interrupted background
  run) — treat this dataset as essentially unmeasured. No N=32 script
  exists for CNN yet (only N=1 through N=24 were requested).
- **MTBench**: NOT started — no prompt file, no scripts exist yet. To add
  it, copy the pattern from `smoke_10random_bins_alpaca_n{N}.py` (Alpaca is
  the closest existing analogue: open-ended, single-turn-ish instruction
  data) for each N, swap the prompt file, and decide `max_new_tokens` based
  on MTBench's actual expected response length (likely closer to 256 than
  64, similar to GSM8K/Alpaca, but verify against real completions before
  trusting throughput comparisons — MTBench answers can run long).
  You will need to source/construct `prompts/prompts_mtbench.json` as a
  flat JSON list of prompt strings, 256 entries, matching the other prompt
  files' format exactly (`json.load` returns `list[str]`).

When adding either dataset, follow §3's group-construction rules exactly
(same seed=101 methodology, same N≤16-vs-N=20/24-vs-N=32 group-reuse
rules) so results stay comparable to the existing three datasets, and
carry forward the retry-hardening pattern from an existing N≥8 script
rather than writing a fresh unhardened one.

## 7. What each mode actually does (plain-language summary)

All entropy-gated modes read `_step_h_mean` — the batch-MEAN entropy of the
model's own next-token distribution, recomputed fresh every decode step —
and compare it to `entropy_gate_h_cutoff` (default 1.35). None of them look
at any individual row's entropy in isolation; the gating decision is
always at the batch level.

- **`entropy_gate`** (baseline): above cutoff → skip the real draft tree
  entirely, do a trivial 1-node verify instead. Below → full depth-8 tree.
  Re-decided fresh every step, no memory.
- **`entropy_gate_v4`**: same entry rule, but the "above cutoff"
  destination is a small REAL tree (`entropy_gate_v4_shrunk_depth=2`)
  instead of a 1-node bypass — softer landing, same instant reversibility.
- **`entropy_gate_v5`**: same entry/shrink as v4, but tries hysteresis on
  the EXIT side — only returns to depth-8 once a rolling window
  (`entropy_gate_v5_exit_window=8`) of REALIZED accept-length saturation
  clears `entropy_gate_v5_exit_saturation=0.75`. **This saturation signal
  essentially never reaches 0.75 in practice** (observed max ~0.66) —
  confirmed via direct log analysis — so v5 is a near-permanent one-way
  latch into the shrunk state, not genuine hysteresis. Despite being
  "broken" this way, it is consistently the single best-performing arm at
  high batch sizes across every dataset/model tested (sometimes by 2x+) —
  staying shrunk turns out to be a good strategy on these workloads, not
  merely a bug that happens not to hurt.
- **`entropy_gate_v6`**: identical latch structure to v5, but the windowed
  EXIT signal is entropy itself (same cutoff, same window size) instead of
  accept-length saturation. This signal has real two-sided support, so v6
  exhibits genuine measured hysteresis (median shrunk-episode length
  exactly equals its window size) — the "fixed" version of v5's idea, but
  usually loses to v5's raw throughput anyway (see report).
- **`echo_full_bd8` / `echo_full_bd2`**: NOT entropy-gated. Static row-
  budget policy (`budget_depth=8` or `=2`) — a separate, older mechanism
  from this project's earlier phase. **Important, confirmed finding:**
  `echo_full_bd2` does NOT physically shrink the draft tree the way
  `entropy_gate_v4/v5/v6`'s shrink does — `budget_depth` only constrains a
  row-allocation BUDGET inside a tree that's still physically built at
  depth 8 every step. This means `echo_full_bd2` pays full depth-8 draft/
  verify cost for depth-2-level acceptance, making it the worst or
  near-worst spec arm at every batch size across every dataset — this is
  a real, confirmed mechanism difference, not a tuning problem, and it's
  why `echo_full_bd2` should not be read as "what a genuinely-shrunk tree
  would do" (that's what v4/v5/v6's shrunk state actually shows).

See `mvss_ext/sglang_budget_gate.py`'s docstrings for the full policy
rationale and every numeric default's justification — it's extensively
self-documented with citations to the specific measurements that motivated
each choice.

## 8. High-level findings so far (see the HTML report for full detail)

- Speculative decoding's advantage over genuine no-spec decoding shrinks
  and eventually REVERSES as batch size grows — no-spec is the worst arm
  at N=1 on every dataset/model, and the best (or tied-best) arm at N=24-32
  on almost every dataset/model. This is the single most consistent
  finding across the whole project.
- `entropy_gate_v5`'s advantage over `v6`/plain `entropy_gate` is highly
  dataset-dependent: 80-100%+ on HumanEval and Alpaca (both lower
  accept-length datasets), but only 5-30% on GSM8K (higher accept-length)
  — on BOTH models. The mechanism (staying shrunk pays off more when
  accept-length is already low, since a big tree buys less) generalizes
  across models; the SIZE of the effect is workload-dependent.
- Qwen3-8B shows the same qualitative patterns as Llama-3.1-8B throughout,
  usually with somewhat MORE extreme margins for `v5` specifically.
