#!/usr/bin/env bash
# Qwen3-32B variant of launch_server.sh, using AngelSlim/Qwen3-32B_eagle3
# as the EAGLE3 draft model (confirmed architecture="LlamaForCausalLMEagle3",
# same format SGLang's loader expects, matching the working Qwen3-8B/
# Llama-3.1 draft pairings -- unlike RedHatAI/Qwen3-32B-speculator.eagle3,
# which uses the incompatible `speculators` library config format and was
# rejected before ever being tried).
#
# mem-fraction-static raised to 0.90 (vs 0.60 for Qwen3-8B): base (62GB) +
# draft (1.4GB) weights alone are ~63.4GB in bf16 -- ~79% of this 80GB H100
# -- so the 8B models' 0.60-0.70 range would fail to even fit the weights.
# This leaves only ~8-9GB for KV cache + activations, genuinely tight,
# especially at higher N.
#
# CONFIRMED OOM at N=64 (full_sweep_qwen32b_recalibrated.py, HumanEval
# dataset, all 7 arms x 3 groups): "CUDA out of memory. Tried to allocate
# 2.32 GiB...77.07 GiB memory in use" -- the server process crashed
# entirely, not just one request. Capping --max-running-requests to 96
# alone did NOT fix it (identical crash, same 77GB used) -- the real
# constraint is mem-fraction-static itself, already near the ceiling
# (weights ~63.4GB of 80GB), not the request-slot count. Lowered to 0.85
# to free real headroom for N=64 concurrent generations (many at
# mt=256) -- if this still OOMs, --context-length is the next lever.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path Qwen/Qwen3-32B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path AngelSlim/Qwen3-32B_eagle3 \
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
  --mem-fraction-static 0.85 \
  --max-running-requests 96 \
  --enable-metrics
