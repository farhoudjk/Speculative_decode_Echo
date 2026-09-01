#!/usr/bin/env bash
# DeepSeek-R1-Distill-Llama-8B variant with a REAL depth-2 draft tree --
# --speculative-num-steps=2 instead of the normal 8, num-draft-tokens
# scaled from 64 (8*8) to 16 (2*8). Same pattern as
# launch_server_qwen3_8b_depth2.sh.
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B \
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
