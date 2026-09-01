#!/usr/bin/env bash
# Qwen3-8B variant with a REAL depth-2 draft tree --
# --speculative-num-steps=2 instead of the normal 8. Same pattern as
# launch_server_llama31_depth2.sh: num-draft-tokens scaled from 64 (8*8)
# to 16 (2*8) to match the smaller real tree shape.
#
# context-length raised to 4096 (from Qwen's normal 2048) -- see
# launch_server_qwen3_8b_ctx4096.sh's comment for why (CNN prompts +
# MT=1024 completions can exceed 2048).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3 \
  --speculative-num-steps 2 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 16 \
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
