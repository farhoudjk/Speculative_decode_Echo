#!/usr/bin/env bash
# Phase 3: waits for run_phase2.sh to finish (PAUSED line), picks the echo-pool
# setting under which HEDGE does best on W6 (choose_pool.py), then runs
# W3, W7, W8, W4 with that setting into that setting's results dir.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs
S="$L/status.txt"

until grep -q "PAUSED" "$S"; do sleep 30; done

DEC=$(python -I /home/ubuntu/sglang_work/choose_pool.py)
echo "$(date -Is) POOL DECISION: $DEC" >> "$S"
CHOICE=$(echo "$DEC" | python -I -c "import json,sys;print(json.load(sys.stdin)['choice'])")
OUT=$(echo "$DEC" | python -I -c "import json,sys;print(json.load(sys.stdin)['out_dir'])")
if [ "$CHOICE" = "pool8" ]; then FLAG="--echo-pool 8"; else FLAG=""; fi
echo "$(date -Is) CONTINUING with choice=$CHOICE flag='$FLAG' out=$OUT" >> "$S"

step() {  # step <name> <args...>
  local name=$1; shift
  echo "$(date -Is) START $name: $*" >> "$S"
  python round3_runs.py "$@" 2>&1 | tee "$L/$name.log"
  local rc=${PIPESTATUS[0]}
  echo "$(date -Is) END   $name rc=$rc" >> "$S"
}

# 2. W3 + W7
step w3_static   closed --model llama --depths 2 3 4 6 8 10 --n 1 8 32 64 128 --datasets gsm8k cnn_dailymail --arms eagle3 --groups 3 --passes 1 $FLAG --out $OUT
step w3_hedge    closed --model llama --depths 10 --n 1 8 32 64 128 --datasets gsm8k cnn_dailymail --arms hedge latch --K 4 --sigma 0.75 1.0 --groups 3 --passes 1 $FLAG --out $OUT
step w7_steplog  steplog --model llama --depths 2 4 6 8 10 --n 1 8 32 128 --datasets gsm8k --arms eagle3 --groups 2 --passes 1 $FLAG --out $OUT
# 3. W8
step w8_2x2      closed --model llama --depths 10 --n 1 8 64 --datasets gsm8k cnn_dailymail --arms eagle3 echo hedge hedge_noecho --groups 5 --passes 3 $FLAG --out $OUT
# 4. W4: lambda_sat = mean of 64/wall over closed rows arm=eagle3,n=64,depth=10,dataset=gsm8k
RATES=$(OUT=$OUT python -I - 2>>"$S" <<'EOF'
import json, os, sys
rows=[json.loads(l) for l in open(os.environ["OUT"] + "/closed.jsonl") if l.strip()]
sel=[r for r in rows if r["arm"]=="eagle3" and r["n"]==64 and r["depth"]==10 and r["dataset"]=="gsm8k" and r["wall"]]
lam=sum(64/r["wall"] for r in sel)/len(sel)
print(f"lambda_sat={lam!r} from {len(sel)} rows", file=sys.stderr)
print(" ".join(repr(f*lam) for f in (0.25,0.5,0.75,1.0,1.25)))
EOF
)
echo "$(date -Is) W4 rates: $RATES" >> "$S"
step w4_openloop openloop --model llama --depths 10 --arms nospec eagle3 echo hedge --rates $RATES --num-requests 400 --reps 2 --max-new-tokens 256 $FLAG --out $OUT
echo "$(date -Is) ALL DONE" >> "$S"
