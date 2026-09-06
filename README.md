# HEDGE: Entropy-Gated Adaptive Tree-Depth Selection for EAGLE3 Speculative Decoding

This repository implements HEDGE, a runtime controller for EAGLE3
speculative decoding in SGLang that adapts draft-tree depth per batch based
on the entropy of the draft model's logits, rather than using a single
fixed tree depth for every request. It also includes three ablations of
HEDGE, a fixed-depth budgeted-scheduling baseline (Echo), the plain EAGLE3
baseline, and a faithful reimplementation of AdaEDL (Agrawal et al., 2024,
arXiv:2410.18351) as a related-work comparison. All seven methods share the
same runtime "budget gate" mechanism and are run through a single
interactive CLI.

## Installation

- Python 3.12
- `pip install -r requirements.txt` (pins `sglang==0.5.16`, `torch==2.11.0`,
  plus `aiohttp` and `transformers`)
- An NVIDIA GPU with a CUDA-compatible PyTorch build. The 8B-parameter
  models require roughly 24GB of VRAM at the batch sizes and context
  lengths used here; the 32B and 70B models require substantially more and
  may need tensor parallelism not configured by this CLI out of the box.
- The patched SGLang worker file must be installed over the corresponding
  file in your SGLang installation. See `budget_gate/README.md` for the
  exact steps; the CLI does not do this automatically.

## Running the CLI

```bash
python cli.py
```

This launches an interactive session that walks through, in order:

1. **Model selection** — choose one or more of the five supported
   model/draft-model pairs, or all of them.
2. **Dataset selection** — choose one or more of the five supported
   datasets, or all of them.
3. **Method selection** — choose one or more of the seven supported
   methods (see table below), or all of them.
4. **Budget depth** — the server's fixed maximum tree-depth budget
   (`speculative-num-steps`), an integer from 3 to 10. AdaEDL ignores this
   and always uses depth 8, per its own protocol; the CLI notes this if
   AdaEDL is selected alongside a depth choice.
5. **Batch size** — one or more of {1, 8, 16, 32, 64, 128, 256}, or all.
6. **Groups and passes** — how many prompt groups to sample and how many
   repeated passes to run per group. Defaults follow the project's
   established convention (5 groups x 3 passes for batch size <= 64, 1
   group x 1 pass for 128/256) but can be overridden.
7. **Calibration gate** — if any selected method requires entropy
   calibration (HEDGE and its three ablations) and a selected model has no
   calibration on record, the CLI explains why and offers to run
   calibration automatically before proceeding.
8. **Confirmation** — a summary of every selection and the total number of
   (model x dataset x method x batch size) cells about to run, with a
   final yes/no prompt.
9. **Execution** — the CLI launches SGLang servers with the correct flags
   per cell, writes the gate's control file, runs the measurement, and
   prints/saves a results table. Compatible consecutive cells (same model,
   same `speculative-eagle-topk` configuration) reuse the same running
   server instead of relaunching.

Pass `--dry-run` to build every configuration and print every server launch
command and control-file payload without starting a server or making any
network calls. Pass `--calibrate MODEL_KEY` to run only the calibration
flow for a single model and exit.

## Calibration

Four of the seven methods (HEDGE, HEDGE-ExitEnt, HEDGE-NoHyst,
HEDGE-Bypass) key their gating decisions off two constants:
`entropy_gate_h_cutoff` (a throughput break-even point between speculative
and non-speculative decoding) and `entropy_v6_h_ref` (a reference entropy
value derived from the draft model's own output distribution). Both are
measured on the specific GPU and software stack running the model, not
universal properties of the model itself — two different GPUs, driver
versions, or even different `torch`/`sglang` builds can shift these values.

Calibration values for Llama-3.1-8B, Qwen3-8B, and DeepSeek-R1-Distill-
Llama-8B, produced during the development of this project, are shipped as
defaults. Qwen3-32B and Llama-3.3-70B-Instruct have no calibration on
record; the CLI refuses to run HEDGE-family methods on them until
calibration is performed. Calibration results are stored in
`config/model_calibration.json`, keyed by model, and are read by the CLI's
main run flow ahead of the shipped defaults whenever an entry exists.

Recalibration is recommended whenever the underlying GPU or software stack
changes, since these are hardware-dependent break-even measurements rather
than fixed constants of the model.

## Supported models

| Model | Draft model |
|---|---|
| meta-llama/Llama-3.1-8B-Instruct | lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge |
| Qwen/Qwen3-8B | Tengyunw/qwen3_8b_eagle3 |
| deepseek-ai/DeepSeek-R1-Distill-Llama-8B | yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B |
| Qwen/Qwen3-32B | AngelSlim/Qwen3-32B_eagle3 |
| meta-llama/Llama-3.3-70B-Instruct | lmsys/sglang-EAGLE3-LLaMA3.3-Instruct-70B |

## Supported datasets

| Dataset | Prompt file |
|---|---|
| HumanEval | `prompts/prompts_humaneval.json` |
| GSM8K | `prompts/prompts_gsm8k.json` |
| Alpaca | `prompts/prompts_alpaca.json` |
| CNN/DailyMail | `prompts/prompts_cnn_dailymail.json` |
| MTBench | `prompts/prompts_mtbench.json` |

## Supported methods

| Method | Description |
|---|---|
| HEDGE | Entropy-gated adaptive tree-depth selection with hysteresis (main method) |
| HEDGE-ExitEnt | HEDGE variant using an entropy-based exit signal in place of the step-count exit window |
| HEDGE-NoHyst | HEDGE without the hysteresis/dwell mechanism on the bypass transition |
| HEDGE-Bypass | Entropy-triggered bypass to a shallow draft tree without HEDGE's depth-scaling policy |
| Echo | Fixed-depth tree with budgeted row-survival scheduling and slack-based revival |
| EAGLE3 | Plain EAGLE3 with a real fixed-depth draft tree and no gating |
| AdaEDL | Faithful reimplementation of AdaEDL (Agrawal et al., 2024) as a topk=1 draft chain with per-token entropy-based early stopping |

AdaEDL requires the server to be launched with
`--speculative-eagle-topk 1 --speculative-num-draft-tokens 9`, distinct
from the other six methods' `--speculative-eagle-topk 8`. The CLI launches
a separate server for AdaEDL runs and does not mix it with topk=8 methods
on the same server process.

## Results

Each CLI run writes a CSV summary (throughput, mean accepted tokens per
step, and p50 end-to-end latency per model/dataset/method/batch-size cell)
to `results/run_<timestamp>.csv`. The `results/` directory is not tracked
in this repository and is created on first run.

## Repository layout

- `cli.py` — CLI entry point.
- `hedge_cli/` — CLI implementation (model/dataset/method registry, gate
  configuration builder, server process management, measurement protocol,
  calibration flow).
- `budget_gate/` — the gate implementation (`sglang_budget_gate.py`) and
  the patched SGLang worker (`eagle_worker_v2.patched.py`) that calls into
  it. See `budget_gate/README.md` for low-level wiring details.
- `prompts/` — the fixed prompt pools used by every method for a fair,
  reproducible comparison at a given dataset and batch size.
- `launch_server_*.sh` — a small number of reference server-launch scripts
  kept for documentation; the CLI does not depend on these and constructs
  its own launch commands programmatically.
- `config/model_calibration.json` — per-model entropy calibration values
  (created by the calibration flow).

Research-only diagnostic scripts used during development (parameter
sweeps, per-request tracing, one-off ablations) are intentionally excluded
from this release; their measurement logic that remains relevant to
reproducing the reported results has been folded into the CLI.

## License

No license file is currently included in this repository. A license should
be added before this code is treated as available for reuse.
