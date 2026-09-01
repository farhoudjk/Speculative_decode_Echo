#!/usr/bin/env bash
# Qwen3-8B variant with a REAL depth-8 draft tree and NO BudgetGate --
# a pure vanilla-EAGLE3 baseline, distinct from echo_full_bd8 (which runs
# the BudgetGate revival mechanism at budget_depth=8). This server's
# --speculative-num-steps=8 IS the mechanism; the gate singleton (if
# present) should be left in "uniform" mode (no-op) via the control file.
#
# Identical spec config to launch_server_qwen3_8b_ctx4096.sh (same
# num-steps/topk/draft-tokens as the normal spec server) -- the only
# meaningful difference at the SERVER level is intent: this is meant to be
# run with the gate in uniform/no-op mode for the whole measurement,
# whereas launch_server_qwen3_8b_ctx4096.sh is meant to be run with real
# gate modes active.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3 \
  --speculative-num-steps 8 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 64 \
  --context-length 4096 \
  --disable-cuda-graph \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.85 \
  --max-running-requests 320 \
  --enable-metrics
