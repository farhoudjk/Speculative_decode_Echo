#!/usr/bin/env bash
# Qwen3-32B + EAGLE3 spec server, modeled on launch_server_qwen3_8b_ctx4096.sh.
# mem-fraction-static matched to the 8B servers' 0.85 -- Qwen3-32B's own
# weights alone are ~65.6GB bf16, so this leaves ~14GB for the draft model
# + KV cache + activations on this H100 NVL's 95.8GB, tighter than the 8B
# models had but this card has enough headroom to try 0.85 directly rather
# than the more conservative 0.75 first guess. If this OOMs, drop back
# down (see launch_server_probe.sh's pattern for finding the ceiling).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-32B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path AngelSlim/Qwen3-32B_eagle3 \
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
