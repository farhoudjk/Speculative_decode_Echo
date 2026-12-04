#!/usr/bin/env bash
# Sequential driver for round-3 runs. Each step logs to logs/<name>.log;
# exit codes go to logs/status.txt. A failed step does not stop later steps.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs
mkdir -p "$L"
S="$L/status.txt"

step() {  # step <name> <args...>
  local name=$1; shift
  echo "$(date -Is) START $name: $*" >> "$S"
  python round3_runs.py "$@" 2>&1 | tee "$L/$name.log"
  local rc=${PIPESTATUS[0]}
  echo "$(date -Is) END   $name rc=$rc" >> "$S"
}

# 1. W6
step w6_llama_T0 closed --model llama --depths 10 --arms eagle3 echo hedge --n 1
step w6_qwen_T0  closed --model qwen  --depths 6  --arms eagle3 echo hedge --n 1
step w6_qwen_T1  closed --model qwen  --depths 6  --arms eagle3 echo hedge --n 1 --temperature 1
# 2. W3 + W7
step w3_static   closed --model llama --depths 2 3 4 6 8 10 --n 1 8 32 64 128 --datasets gsm8k cnn_dailymail --arms eagle3 --groups 3 --passes 1
step w3_hedge    closed --model llama --depths 10 --n 1 8 32 64 128 --datasets gsm8k cnn_dailymail --arms hedge latch --K 4 --sigma 0.75 1.0 --groups 3 --passes 1
step w7_steplog  steplog --model llama --depths 2 4 6 8 10 --n 1 8 32 128 --datasets gsm8k --arms eagle3 --groups 2 --passes 1
# 3. W8
step w8_2x2      closed --model llama --depths 10 --n 1 8 64 --datasets gsm8k cnn_dailymail --arms eagle3 echo hedge hedge_noecho --groups 5 --passes 3
# 4. W4: lambda_sat = mean of 64/wall over closed rows arm=eagle3,n=64,depth=10,dataset=gsm8k
RATES=$(python -I - 2>>"$S" <<'EOF'
import json
rows=[json.loads(l) for l in open("results_round3/closed.jsonl") if l.strip()]
sel=[r for r in rows if r["arm"]=="eagle3" and r["n"]==64 and r["depth"]==10 and r["dataset"]=="gsm8k" and r["wall"]]
lam=sum(64/r["wall"] for r in sel)/len(sel)
import sys
print(f"lambda_sat={lam!r} from {len(sel)} rows", file=sys.stderr)
print(" ".join(repr(f*lam) for f in (0.25,0.5,0.75,1.0,1.25)))
EOF
)
echo "$(date -Is) W4 rates: $RATES" >> "$S"
step w4_openloop openloop --model llama --depths 10 --arms nospec eagle3 echo hedge --rates $RATES --num-requests 400 --reps 2 --max-new-tokens 256
echo "$(date -Is) ALL DONE" >> "$S"
