#!/usr/bin/env bash
# Llama-3.1-8B-Instruct variant of launch_server.sh, using the SGLang-team
# EAGLE3 draft model trained specifically for this base model + SGLang's
# loading path (lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForice).
# Same budget-gate wiring as launch_server.sh; context bumped to comfortably
# hold prompt + max_new_tokens=1024 runs.
set -e

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge \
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
  --mem-fraction-static 0.65 \
  --max-running-requests 320
