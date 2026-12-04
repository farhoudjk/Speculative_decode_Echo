#!/usr/bin/env bash
# Phase 2: replaces run_all.sh after W6 Qwen T=0. Finishes W6, runs the
# --echo-pool 8 W6 repeats into results_round3_pool8/, then stops for a decision.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs
S="$L/status.txt"

# Wait for the orphaned w6_qwen_T0 python process (started by run_all.sh).
PID=$1
while kill -0 "$PID" 2>/dev/null; do sleep 10; done
N=$(grep -c "tok/s" "$L/w6_qwen_T0.log")
TB=$(grep -c "Traceback" "$L/w6_qwen_T0.log")
echo "$(date -Is) END   w6_qwen_T0 rc=unknown(orphaned) passes=$N/450 tracebacks=$TB" >> "$S"

step() {  # step <name> <args...>
  local name=$1; shift
  echo "$(date -Is) START $name: $*" >> "$S"
  python round3_runs.py "$@" 2>&1 | tee "$L/$name.log"
  local rc=${PIPESTATUS[0]}
  echo "$(date -Is) END   $name rc=$rc" >> "$S"
}

step w6_qwen_T1       closed --model qwen  --depths 6  --arms eagle3 echo hedge --n 1 --temperature 1
P8=results_round3_pool8
step w6p8_llama_T0    closed --model llama --depths 10 --arms eagle3 echo hedge --n 1 --echo-pool 8 --out $P8
step w6p8_qwen_T0     closed --model qwen  --depths 6  --arms eagle3 echo hedge --n 1 --echo-pool 8 --out $P8
step w6p8_qwen_T1     closed --model qwen  --depths 6  --arms eagle3 echo hedge --n 1 --temperature 1 --echo-pool 8 --out $P8
echo "$(date -Is) PAUSED: awaiting decision on echo-pool for W3/W7/W8/W4" >> "$S"
