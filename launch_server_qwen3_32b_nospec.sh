#!/usr/bin/env bash
# No-speculative-decoding baseline for Qwen3-32B, matching
# launch_server_qwen3_32b.sh (the spec server) minus the --speculative-*
# flags and the draft model -- same base model, context-length, dtype,
# attention-backend, so the comparison isolates spec-decoding's effect,
# not an unrelated server-config difference. Used to calibrate
# entropy_gate_h_cutoff (the real spec-vs-no-spec throughput crossover),
# same method as the original Qwen3-8B/Llama-3.1 calibration -- see
# entropy_gate_h_cutoff's docstring in mvss_ext/sglang_budget_gate.py.
#
# mem-fraction-static: base-only weights (~62GB bf16, no draft model) are
# lighter than the spec server's 63.4GB, so more headroom is available for
# KV cache -- 0.85 leaves clear margin vs the spec server's already-tight
# 0.90 while still being generous (matches the pattern of
# launch_server_qwen3_8b_nospec.sh raising mem-fraction vs its spec
# counterpart).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-32B \
  --context-length 2048 \
  --disable-cuda-graph \
  --attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.85 \
  --max-running-requests 320 \
  --enable-metrics
