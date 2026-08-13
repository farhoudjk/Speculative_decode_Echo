#!/usr/bin/env bash
# Launches the SGLang server with EAGLE3 speculative decoding + the custom
# budget-gate draft-row scheduler wired in (see mvss_ext/README.md for the
# patch step this depends on). Same config used for every experiment in
# results/sweep_report.html and results/diagnostic_report.html.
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
  --mem-fraction-static 0.75 \
  --max-running-requests 320
