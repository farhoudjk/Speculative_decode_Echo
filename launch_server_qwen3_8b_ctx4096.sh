#!/usr/bin/env bash
# Qwen3-8B + EAGLE3 spec server (same as launch_server.sh), but with
# --context-length raised to 4096 (from 2048) -- needed for the paper's
# N=1, MT=1024 experiment: some CNN/DailyMail prompts run ~600-900 tokens,
# which plus a 1024-token completion can exceed 2048. Matches Llama's own
# context-length (launch_server_llama31.sh already uses 4096).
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
