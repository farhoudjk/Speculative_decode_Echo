#!/usr/bin/env bash
# Waits for the run_v3.sh process (PID 131280) to EXIT, then reruns:
#  (1) W3 hedge in full (lost to the server collision), (2) W3 static cells lost when the
#  depth-8 server died (depth 8 n=128; depth 10 all n). Server log copied after each run.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"; W=/home/ubuntu/sglang_work
while kill -0 131280 2>/dev/null; do sleep 30; done
fix() {  # fix <name> <args...>
  local name=$1; shift
  echo "$(date -Is) START v3_$name: $*" >> "$S"
  python $W/r3v3.py "$@" --out results_round3_v3 2>&1 | tee "$L/v3_$name.log"
  local rc=${PIPESTATUS[0]}
  cp $W/server_round3.log "$L/server_$name.log"
  echo "$(date -Is) END   v3_$name rc=$rc" >> "$S"
}
fix w3_hedge_rerun   closed --model llama --depths 10 --n 1 8 32 64 128 --datasets gsm8k cnn_dailymail --arms hedge latch --K 2 --sigma 0.75 1.0 --groups 3 --passes 1
fix w3_static_fix_d8 closed --model llama --depths 8 --n 128 --datasets gsm8k cnn_dailymail --arms eagle3 --groups 3 --passes 1
fix w3_static_fix_d10 closed --model llama --depths 10 --n 1 8 32 64 128 --datasets gsm8k cnn_dailymail --arms eagle3 --groups 3 --passes 1
echo "$(date -Is) FIX RUNS FINISHED" >> "$S"
