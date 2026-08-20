#!/usr/bin/env bash
# One-off variant of launch_server.sh for n=256 testing only. Same config,
# except mem-fraction-static lowered to 0.50 (from 0.60) -- n=256 OOM'd at
# 0.60 in the target model's verify-phase logits copy (torch.OutOfMemoryError,
# 6.52 GiB alloc attempt, only 6.23 GiB free -- a genuine capacity ceiling,
# same class of failure documented in launch_server.sh for the 0.70 case at
# n=256). Kept as a SEPARATE script rather than lowering the shared
# launch_server.sh permanently: that would cost KV cache headroom on every
# n=64/n=128 run too, where 0.60 is already validated and unnecessary to
# change.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3 \
  --speculative-num-steps 8 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 64 \
  --context-length 2048 \
  --disable-cuda-graph \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.50 \
  --max-running-requests 320 \
  --enable-metrics
