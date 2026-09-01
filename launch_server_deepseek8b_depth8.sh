#!/usr/bin/env bash
# DeepSeek-R1-Distill-Llama-8B variant with a REAL depth-8 draft tree and
# NO BudgetGate -- a pure vanilla-EAGLE3 baseline, distinct from
# echo_full_bd8 (which runs the BudgetGate revival mechanism at
# budget_depth=8). Identical spec config to launch_server_deepseek8b_ctx4096.sh
# -- run with the gate in uniform/no-op mode for the whole measurement.
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B \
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
