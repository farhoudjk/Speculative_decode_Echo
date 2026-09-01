#!/usr/bin/env bash
# Llama-3.1-8B-Instruct variant with a REAL depth-3 draft tree --
# --speculative-num-steps=3 instead of the normal 8. Same pattern as
# launch_server_llama31_depth2.sh: num-draft-tokens scaled from 64 (8*8)
# to 24 (3*8) to match the smaller real tree shape.
#
# mem-fraction-static kept at this L40S's own tuned 0.65 (matching
# launch_server_llama31.sh), NOT the 0.9 pulled in from the H100 branch's
# depth2 script -- that value was tuned for a different, larger GPU.
set -e

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 24 \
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
