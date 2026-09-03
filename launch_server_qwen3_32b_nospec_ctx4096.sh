#!/usr/bin/env bash
# No-speculative-decoding baseline for Qwen3-32B, matching
# launch_server_qwen3_32b_ctx4096.sh minus the --speculative-* flags. No
# draft model loaded, so more memory headroom than the spec servers --
# mem-fraction-static matched to the spec servers' 0.85 for a clean
# apples-to-apples comparison (same pattern as
# launch_server_qwen3_8b_nospec_ctx4096.sh keeping 0.85 to match its own
# spec sibling rather than maximizing for itself).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-32B \
  --context-length 4096 \
  --disable-cuda-graph \
  --attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.85 \
  --max-running-requests 320 \
  --enable-metrics
