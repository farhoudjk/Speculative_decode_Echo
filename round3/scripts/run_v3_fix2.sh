#!/usr/bin/env bash
# Waits for run_v3_fix.sh (PID 211093) to EXIT, then reruns the W7 cells lost when the
# depth-8 server died again before n=128 (depth 8 n=128; depth 10 all n). Server log copied after each.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"; W=/home/ubuntu/sglang_work
while kill -0 211093 2>/dev/null; do sleep 30; done
fix() {
  local name=$1; shift
  echo "$(date -Is) START v3_$name: $*" >> "$S"
  python $W/r3v3.py "$@" --out results_round3_v3 2>&1 | tee "$L/v3_$name.log"
  local rc=${PIPESTATUS[0]}
  cp $W/server_round3.log "$L/server_$name.log"
  echo "$(date -Is) END   v3_$name rc=$rc" >> "$S"
}
fix w7_fix_d8  steplog --model llama --depths 8  --n 128 --datasets gsm8k --arms eagle3 --groups 2 --passes 1
fix w7_fix_d10 steplog --model llama --depths 10 --n 1 8 32 128 --datasets gsm8k --arms eagle3 --groups 2 --passes 1
echo "$(date -Is) FIX2 RUNS FINISHED" >> "$S"
