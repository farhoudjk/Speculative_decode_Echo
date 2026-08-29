#!/usr/bin/env bash
# Qwen3-32B variant with a REAL depth-2 draft tree -- --speculative-num-steps=2
# instead of the normal 8, no gating (mode=uniform on the control file gives
# a true structural no-gate baseline at shallow depth). Distinct from
# echo_full_bd2 (a depth-8 tree with budget_depth=2, which only limits how
# many row-steps the shared budget pool affords -- the TREE itself is still
# 8 steps deep, just budget-starved). This script actually builds a smaller
# tree, matching the same shrunk-tree sizing convention used elsewhere in
# this codebase for entropy_gate_v4's shrunk state
# (mvss_ext/eagle_worker_v2.patched.py: draft_tokens = max(2, shrunk_depth *
# topk)) -- num-draft-tokens scaled down from 64 (8*8) to 16 (2*8) to match
# the real tree shape instead of reusing the depth-8 tree's sizing.
#
# mem-fraction-static/max-running-requests match the fixed depth-8 launch
# script (launch_server_qwen3_32b.sh) -- 0.85 / 96, same OOM history at
# N=64 applies regardless of tree depth (weights are the dominant memory
# cost, not the draft tree).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-32B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path AngelSlim/Qwen3-32B_eagle3 \
  --speculative-num-steps 2 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 16 \
  --context-length 2048 \
  --disable-cuda-graph \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.85 \
  --max-running-requests 96 \
  --enable-metrics
