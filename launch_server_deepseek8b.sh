#!/usr/bin/env bash
# DeepSeek-R1-Distill-Llama-8B variant of launch_server.sh, using the
# official EAGLE3 draft checkpoint (yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B,
# config verified: architectures=["LlamaForCausalLM"], num_hidden_layers=1 --
# the correct lightweight draft-head shape, unlike the Vicuna-13B checkpoint
# tested earlier which had num_hidden_layers=40, a mismatch never fully
# root-caused before that investigation was stopped). Target model ships as
# safetensors + generation_config.json (Vicuna's didn't have either), so this
# is a materially better-positioned checkpoint pair than Vicuna was.
#
# mem-fraction-static=0.70, matching the Qwen3-8B small-batch setting
# (launch_server.sh) -- same size class (8B target + small draft head), no
# reason to expect different memory behavior. Safe for n<=128; n=256 OOMs at
# this level (same as Qwen3) -- use launch_server_deepseek8b_n256.sh
# (mem-fraction-static=0.52) for n=256 cells.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

set -e

python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B \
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
  --mem-fraction-static 0.70 \
  --max-running-requests 320 \
  --enable-metrics
