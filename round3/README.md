# Round-3 reviewer experiments (W3, W4, W6, W7, W8)

Run on 1x NVIDIA L40S (44 GiB usable), SGLang 0.5.16, `--mem-fraction-static 0.85`.
All numbers in `analysis/` were written by the scripts; nothing was edited by hand.

## Settings used for the final results (`results_v3/`)

| | Llama-3.1-8B | Qwen3-8B |
|---|---|---|
| Server depth D_full | 10 | 6 |
| H* (`entropy_gate_h_cutoff`) | 1.6 | 1.2 |
| Exit window K | 2 | 2 |
| Exit saturation sigma* | 0.75 (W3 also sweeps 1.0 and a latch, sigma*=1.01) | 0.75 |
| Entropy read | no-wait ("async") gate, see `scripts/patch_async.py` | original synchronous read |

* H* was recalibrated on this GPU (the registry ships 1.35 for both models).
  Calibration runs are in `calibration/` (see below).
* The async gate was kept only where it measured faster than the synchronous one
  (`scripts/v3_decision.json`: Llama 1.040x, Qwen 0.997x).
* Every arm uses the same draft pool (budget_depth = server depth). The paper's
  EAGLE3/ECHO arms used 8.
* `scripts/r3v3.py` is the wrapper around `round3_runs.py` that applies these settings;
  `round3_runs.py` itself is unchanged.

## Layout

| Path | Contents |
|---|---|
| `results_v3/closed_w6only.jsonl` | W6 rows only (snapshot taken right after W6) |
| `results_v3/closed.jsonl` | W6 + W3 + W8 closed-loop rows |
| `results_v3/steplog.jsonl` | W7 step-time rows |
| `results_v3/openloop.jsonl` | W4 open-loop rows |
| `results_v3/quarantine_w3hedge_collision.jsonl` | 7 W3-hedge rows removed because two servers ran on the GPU at once (an operator error); those cells were rerun |
| `analysis/analysis_outputs.txt` | Full output of the six `analyze_round3.py` commands |
| `analysis/w4_slo_ci.txt` | W4 SLO attainment with 95% CIs (`scripts/w4_ci.py`, block bootstrap over requests, blocks of 40) |
| `analysis/table_openloop.tex` | W4 latency-percentile table for the paper |
| `calibration/` | qcal, qcal2, qcal3 (Qwen H*, K, sigma*), hsweep, ksweep, diag (Llama), ovh (fixed-overhead breakdown), async, async_llama (async-vs-sync gate) |
| `superseded/` | Earlier runs with older settings (v1: K=4, H*=1.35; v2: K=2, H*=1.6, partial). Not used in the results |
| `scripts/` | Run drivers, wrappers, the worker patch and analysis helpers |
| `logs/` | Driver logs, `status.txt` (UTC timestamps) and server logs |

Reproduce the analysis from the repo root:

```
python analyze_round3.py w6 round3/results_v3/closed_w6only.jsonl --baseline eagle3
python analyze_round3.py w6 round3/results_v3/closed_w6only.jsonl --baseline echo
python analyze_round3.py w3 round3/results_v3/closed.jsonl
python analyze_round3.py w8 round3/results_v3/closed.jsonl
python analyze_round3.py w7 round3/results_v3/steplog.jsonl
python analyze_round3.py w4 round3/results_v3/openloop.jsonl --slo-ttft 2.0 --slo-tpot 0.05
```

## Missing or reduced cells

All failures are CUDA out-of-memory errors in the verify forward pass (confirmed in `logs/server_*.log`).

| Cell | Status |
|---|---|
| W3 EAGLE3, depth 8 and 10, n=128 | out of memory, no rows |
| W3 HEDGE / latch, n=128 | out of memory; one failed row (hedge_K2_s0.75, gsm8k, n=128, group 0, 0 tok/s) remains in `closed.jsonl` and shows as 0 tok/s in the W3 output |
| W7 depth 8 and 10, n=128 | out of memory; the 65-128 bin fit uses depths 2-6 only |
| W4 rate 3.25 req/s, EAGLE3 / ECHO / HEDGE | out of memory, no data |
| W4 rate 2.60 req/s, ECHO and HEDGE | 1 of 2 repetitions |
| n=128 / n=64 | 2 / 4 prompt groups by design (incomplete groups are dropped) |
