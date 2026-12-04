#!/usr/bin/env bash
# Round-3 plan, v2: HEDGE with K=2, H*=1.6 (r3v2.py). Output results_round3_v2/.
# Logs: logs/v2_<step>.log; status lines in logs/status.txt. Failed steps do not stop later ones.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs
S="$L/status.txt"
OUT=results_round3_v2
mkdir -p "$OUT"

step() {  # step <name> <args...>
  local name=$1; shift
  echo "$(date -Is) START v2_$name: $*" >> "$S"
  python /home/ubuntu/sglang_work/r3v2.py "$@" --out $OUT 2>&1 | tee "$L/v2_$name.log"
  local rc=${PIPESTATUS[0]}
  echo "$(date -Is) END   v2_$name rc=$rc" >> "$S"
}

# 1. W6
step w6_llama_T0 closed --model llama --depths 10 --arms eagle3 echo hedge --n 1
step w6_qwen_T0  closed --model qwen  --depths 6  --arms eagle3 echo hedge --n 1
step w6_qwen_T1  closed --model qwen  --depths 6  --arms eagle3 echo hedge --n 1 --temperature 1
cp "$OUT/closed.jsonl" "$OUT/closed_w6only.jsonl"
echo "$(date -Is) SNAPSHOT $OUT/closed_w6only.jsonl ($(wc -l < $OUT/closed_w6only.jsonl) rows)" >> "$S"
# 2. W3 + W7
step w3_static   closed --model llama --depths 2 3 4 6 8 10 --n 1 8 32 64 128 --datasets gsm8k cnn_dailymail --arms eagle3 --groups 3 --passes 1
step w3_hedge    closed --model llama --depths 10 --n 1 8 32 64 128 --datasets gsm8k cnn_dailymail --arms hedge latch --K 2 --sigma 0.75 1.0 --groups 3 --passes 1
step w7_steplog  steplog --model llama --depths 2 4 6 8 10 --n 1 8 32 128 --datasets gsm8k --arms eagle3 --groups 2 --passes 1
# 3. W8
step w8_2x2      closed --model llama --depths 10 --n 1 8 64 --datasets gsm8k cnn_dailymail --arms eagle3 echo hedge hedge_noecho --groups 5 --passes 3
# 4. W4: lambda_sat = mean of 64/wall over closed rows arm=eagle3,n=64,depth=10,dataset=gsm8k
RATES=$(python -I - 2>>"$S" <<'EOF'
import json, sys
rows=[json.loads(l) for l in open("results_round3_v2/closed.jsonl") if l.strip()]
sel=[r for r in rows if r["arm"]=="eagle3" and r["n"]==64 and r["depth"]==10 and r["dataset"]=="gsm8k" and r["wall"]]
lam=sum(64/r["wall"] for r in sel)/len(sel)
print(f"lambda_sat={lam!r} from {len(sel)} rows", file=sys.stderr)
print(" ".join(repr(f*lam) for f in (0.25,0.5,0.75,1.0,1.25)))
EOF
)
echo "$(date -Is) W4 rates: $RATES" >> "$S"
step w4_openloop openloop --model llama --depths 10 --arms nospec eagle3 echo hedge --rates $RATES --num-requests 400 --reps 2 --max-new-tokens 256
echo "$(date -Is) ALL DONE v2" >> "$S"
