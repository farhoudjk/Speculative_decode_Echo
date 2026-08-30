#!/usr/bin/env bash
# Llama-3.3-70B-Instruct baseline, UNPATCHED sglang (no entropy_gate/mvss_ext
# wiring) -- this repo's mvss_ext/eagle_worker_v2.patched.py was built
# against sglang 0.5.16's internals (BaseDraftWorker, ModelWorkerBatch, ...),
# which were substantially restructured by sglang 0.5.10 (EagleDraftWorkerBase,
# ScheduleBatch, new AdaptiveController/SpecRuntimeState machinery, ~1900
# changed lines in eagle_worker_v2.py alone). sglang 0.5.10 was used here
# instead of the repo's pinned 0.5.16 because 0.5.16 (and everything from
# 0.5.12.post1 on) hard-requires CUDA 13 packages (cuda-python>=13.0,
# flashinfer_python[cu13], nvidia-cutlass-dsl[cu13]), incompatible with this
# pod's driver (570.195.03, CUDA 12.8 max). 0.5.10 is the newest release
# still built for CUDA 12.9 with no cu13 markers. Get this baseline working
# first; porting the entropy_gate patch to 0.5.10's API is separate,
# deferred work.
#
# Base: meta-llama/Llama-3.3-70B-Instruct (gated, ~141GB bf16 safetensors).
# Draft: lmsys/sglang-EAGLE3-LLaMA3.3-Instruct-70B (pre-converted SGLang-
# compatible fork of yuhuili/EAGLE3-LLaMA3.3-Instruct-70B -- same weights,
# architectures already set to LlamaForCausalLMEagle3, no config edits
# needed). Both models cached under HF_HOME below.
#
# --tp-size 3 was tried first (all 3 A100s) but CONFIRMED FAILS: Llama-3.3-
# 70B has 64 attention heads, and sglang/srt/models/llama.py asserts
# total_num_heads % tp_size == 0 at model-init time (64 % 3 != 0). Using
# --tp-size 2 instead (32 heads/2, 4 KV heads/2 -- clean split). This
# leaves the 3rd GPU idle; --tp-size 1 is not viable (70B bf16 ~141GB
# exceeds a single 80GB GPU).
export HF_HOME=/root/hf_cache
source /workspace/hf_token.env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Draft model's max_position_embeddings is 2048; target context-length here
# (4096) exceeds it. Same situation documented in launch_server_llama31.sh.
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

set -e

python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.3-70B-Instruct \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path lmsys/sglang-EAGLE3-LLaMA3.3-Instruct-70B \
  --speculative-num-steps 8 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 64 \
  --tp-size 2 \
  --context-length 4096 \
  --disable-cuda-graph \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.94 \
  --max-running-requests 32 \
  --enable-metrics
