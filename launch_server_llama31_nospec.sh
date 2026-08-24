#!/usr/bin/env bash
# Baseline for K_max speedup calibration: same Llama-3.1-8B-Instruct target
# model, NO speculative decoding at all (no --speculative-algorithm, no
# draft model). Used to compute real speedup = spec_throughput /
# baseline_throughput for each budget_depth tested in
# scripts/calibrate_kmax_saturation.py, at the same n=64/rate=8 load point,
# on the same server args (context-length, dtype, attention-backend)
# otherwise held identical so the comparison isolates spec-decoding's
# effect, not an unrelated server-config difference.
set -e

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --context-length 4096 \
  --disable-cuda-graph \
  --attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.70 \
  --max-running-requests 320 \
  --enable-metrics
