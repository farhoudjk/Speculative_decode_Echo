#!/usr/bin/env bash
# Launches the SGLang server with EAGLE3 speculative decoding + the custom
# budget-gate draft-row scheduler wired in (see mvss_ext/README.md for the
# patch step this depends on). Same config used for every experiment in
# results/sweep_report.html and results/diagnostic_report.html.
#
# mem-fraction-static lowered from 0.75 (original A6000 48GB tuning): this
# L40S has 46068 MiB, not 48GB. expandable_segments fixes allocator
# fragmentation from repeated flush_cache/warmup/run cycles in eager mode
# (--disable-cuda-graph) -- confirmed via a 0.70 run where n=128 succeeded
# clean but n=256 still OOM'd with only 171 MiB reserved-but-unallocated,
# i.e. a genuine capacity ceiling, not fragmentation, at 0.70 + n=256 + mt=256.
# 0.60 leaves more headroom for that cell's verify-phase logits spike.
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
  --mem-fraction-static 0.60 \
  --max-running-requests 320 \
  --enable-metrics
