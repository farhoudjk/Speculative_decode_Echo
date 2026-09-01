#!/usr/bin/env bash
# No-speculative-decoding baseline for DeepSeek-R1-Distill-Llama-8B,
# matching launch_server_deepseek8b_ctx4096.sh minus the --speculative-*
# flags. --context-length raised to 4096 for the same reason as that
# script (CNN prompts + MT=1024 completions can exceed 2048).
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --context-length 4096 \
  --disable-cuda-graph \
  --attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.85 \
  --max-running-requests 320 \
  --enable-metrics
