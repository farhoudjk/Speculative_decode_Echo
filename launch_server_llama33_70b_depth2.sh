#!/usr/bin/env bash
# Llama-3.3-70B-Instruct variant with a REAL depth-2 draft tree --
# --speculative-num-steps=2 instead of the normal 8, num-draft-tokens
# scaled from 64 (8*8) to 16 (2*8) to match the smaller real tree shape.
# Same pattern as launch_server_llama31_depth2.sh / launch_server_qwen3_32b_
# depth2.sh. Used as the genuine static depth-2 baseline arm in the final
# experiments (results/final_experiments/) -- distinct from entropy_gate_v4's
# SHRUNK state (also depth-2), which only runs above the entropy cutoff;
# this server runs depth-2 for EVERY decode step, unconditionally.
export HF_HOME=/root/hf_cache
source /workspace/hf_token.env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

set -e

python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.3-70B-Instruct \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path lmsys/sglang-EAGLE3-LLaMA3.3-Instruct-70B \
  --speculative-num-steps 2 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 16 \
  --tp-size 2 \
  --context-length 4096 \
  --disable-cuda-graph \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.94 \
  --max-running-requests 32 \
  --enable-metrics
