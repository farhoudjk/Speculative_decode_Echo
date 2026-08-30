#!/usr/bin/env bash
# No-speculative-decoding baseline for Llama-3.3-70B-Instruct, matching
# launch_server_llama33_70b.sh (the spec server) minus the --speculative-*
# flags and the draft model -- same base model, TP degree, context-length,
# dtype, attention-backend, so the comparison isolates spec-decoding's
# effect, not an unrelated server-config difference. Used for the genuine
# no-spec baseline arm in the final-experiments sweep.
#
# --disable-piecewise-cuda-graph added after a CONFIRMED crash: without
# --speculative-algorithm set, sglang does NOT auto-disable piecewise CUDA
# graph capture the way it apparently does for the spec server (whose
# server_args dump showed disable_piecewise_cuda_graph=True even though
# only --disable-cuda-graph was passed on its command line -- some
# speculative-decoding-triggered default). Without this flag, server boot
# crashed with "RuntimeError: invalid argument" inside sgl_kernel's custom
# all-reduce IPC buffer registration (custom_all_reduce.cuh:350), during
# piecewise CUDA graph capture for extend/prefill -- --disable-cuda-graph
# alone only covers decode-step graphs, not this separate piecewise path.
export HF_HOME=/root/hf_cache
source /workspace/hf_token.env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.3-70B-Instruct \
  --tp-size 2 \
  --context-length 4096 \
  --disable-cuda-graph \
  --disable-piecewise-cuda-graph \
  --attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.94 \
  --max-running-requests 32 \
  --enable-metrics
