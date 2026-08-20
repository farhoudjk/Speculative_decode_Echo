#!/usr/bin/env bash
# Isolation test: does Vicuna-13B-v1.3 ALONE (no EAGLE3, no speculative
# decoding) fit on this 46GB L40S at all? launch_server_vicuna13b.sh OOM'd
# during target-model layer CONSTRUCTION alone (44.16/44.39 GiB used before
# KV cache or the draft model even loaded) -- this isolates whether that's
# a base-model-size problem or something specific to the speculative-decode
# path's extra allocations (draft KV pool, tree-verify buffers, etc).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path lmsys/vicuna-13b-v1.3 \
  --context-length 1024 \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.60 \
  --max-running-requests 16
