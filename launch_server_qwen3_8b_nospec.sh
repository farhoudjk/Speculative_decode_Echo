#!/usr/bin/env bash
# No-speculative-decoding baseline for Qwen3-8B, matching launch_server.sh
# (the Qwen3-8B + EAGLE3 spec server) minus the --speculative-* flags --
# same model, context-length, dtype, attention-backend so the comparison
# isolates spec-decoding's effect, not an unrelated server-config
# difference. mem-fraction-static raised to 0.70 (vs the spec server's
# 0.60) since dropping the draft model and its KV cache frees real memory
# headroom -- matches the pattern of launch_server_llama31_nospec.sh
# (0.70) vs launch_server_llama31.sh (0.65).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --context-length 2048 \
  --disable-cuda-graph \
  --attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.70 \
  --max-running-requests 320 \
  --enable-metrics
