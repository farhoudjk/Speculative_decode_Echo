#!/usr/bin/env bash
# Waits for run_v3_fix2.sh (PID 215969) to EXIT, then reruns the W4 cells lost when the server died
# during eagle3 rate 2.60 rep 1: eagle3 at 2.60 and 3.25 (2 reps; 2.60 will then have 3 samples),
# echo and hedge at all rates. Same rates as the original W4 step.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"; W=/home/ubuntu/sglang_work
while kill -0 215969 2>/dev/null; do sleep 30; done
R="0.6508915736799447 1.3017831473598893 1.952674721039834 2.6035662947197786 3.254457868399723"
fix() {
  local name=$1; shift
  echo "$(date -Is) START v3_$name: $*" >> "$S"
  python $W/r3v3.py "$@" --out results_round3_v3 2>&1 | tee "$L/v3_$name.log"
  local rc=${PIPESTATUS[0]}
  cp $W/server_round3.log "$L/server_$name.log"
  echo "$(date -Is) END   v3_$name rc=$rc" >> "$S"
}
fix w4_fix_eagle3 openloop --model llama --depths 10 --arms eagle3 --rates 2.6035662947197786 3.254457868399723 --num-requests 400 --reps 2 --max-new-tokens 256
fix w4_fix_echo   openloop --model llama --depths 10 --arms echo  --rates $R --num-requests 400 --reps 2 --max-new-tokens 256
fix w4_fix_hedge  openloop --model llama --depths 10 --arms hedge --rates $R --num-requests 400 --reps 2 --max-new-tokens 256
echo "$(date -Is) FIX3 RUNS FINISHED" >> "$S"
