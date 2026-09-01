#!/usr/bin/env bash
# DeepSeek-R1-Distill-Llama-8B + EAGLE3 spec server (same as
# launch_server_deepseek8b.sh), but with --context-length raised to 4096
# (from 2048) -- needed for the paper's N=1, MT=1024 experiment: some
# CNN/DailyMail prompts run ~600-900 tokens, which plus a 1024-token
# completion can exceed 2048. Matches the same fix applied to Qwen
# (launch_server_qwen3_8b_ctx4096.sh).
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B \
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
