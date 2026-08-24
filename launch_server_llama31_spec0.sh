#!/usr/bin/env bash
# Same as launch_server_llama31.sh, but speculative_num_steps=0 -- the
# EXISTING static bypass path (forward_batch_generation's
# `if self.speculative_num_steps == 0:` branch calls _build_trivial_verify_input
# instead of draft(), then still runs _draft_extend_for_decode unconditionally
# to keep draft KV warm). Used as the "normal decode" timing arm for
# entropy_gate's h_cutoff calibration -- NOT a plain non-spec server (that's
# launch_server_llama31_nospec.sh, a different process with no draft model
# loaded at all); this one keeps EAGLE3 loaded and its KV cache continuously
# warm, isolating exactly the timing difference entropy_gate's bypass branch
# would trade off.
set -e

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge \
  --speculative-num-steps 0 \
  --speculative-eagle-topk 8 \
  --speculative-num-draft-tokens 1 \
  --context-length 4096 \
  --disable-cuda-graph \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --dtype bfloat16 \
  --port 30000 \
  --host 127.0.0.1 \
  --mem-fraction-static 0.65 \
  --max-running-requests 320
