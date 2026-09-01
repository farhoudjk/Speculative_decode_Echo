#!/usr/bin/env bash
# Vicuna-13B-v1.3 variant of launch_server.sh, testing whether
# yuhuili/EAGLE3-Vicuna1.3-13B (the official EAGLE3 draft checkpoint from
# the SafeAILab/EAGLE authors) loads under SGLang's --speculative-algorithm
# EAGLE3 path. UNVERIFIED COMPATIBILITY as of writing: its config.json shows
# architectures=["LlamaForCausalLM"] with num_hidden_layers=40 (a full-size
# model shape), not the ["LlamaForCausalLMEagle3"] / num_hidden_layers=1
# shape our working Tengyunw/qwen3_8b_eagle3 draft model uses -- this
# checkpoint may be packaged for the original SafeAILab/EAGLE research
# codebase's own harness, not SGLang's loader. This script is the fast,
# cheap way to find out for certain rather than guessing further.
#
# mem-fraction-static: the isolation test (launch_server_vicuna13b_isolate.sh,
# no speculative decoding) showed 0.40 was too LOW -- mem-fraction-static
# bounds TOTAL GPU usage including weights, not just KV cache; SGLang's own
# error at 0.30 reported the true minimum viable value (0.554) for the base
# model alone. 0.60 booted the base model cleanly with 16.6GB still free.
# Using 0.60 here too as a starting point for the speculative-decode path,
# which needs additional draft-model + draft-KV-pool + tree-verify buffer
# memory on top of that.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path lmsys/vicuna-13b-v1.3 \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path yuhuili/EAGLE3-Vicuna1.3-13B \
  --speculative-num-steps 8 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 64 \
  --context-length 1024 \
  --disable-cuda-graph \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.85 \
  --max-running-requests 64 \
  --enable-metrics
