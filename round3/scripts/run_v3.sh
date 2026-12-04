#!/usr/bin/env bash
# Unattended: decide old/new gate per model, then the full round-3 plan -> results_round3_v3.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"; W=/home/ubuntu/sglang_work
OUT=results_round3_v3
step() {  # step <name> <args...>
  local name=$1; shift
  echo "$(date -Is) START v3_$name: $*" >> "$S"
  python $W/r3v3.py "$@" --out $OUT 2>&1 | tee "$L/v3_$name.log"
  local rc=${PIPESTATUS[0]}
  echo "$(date -Is) END   v3_$name rc=$rc" >> "$S"
}
# 0. wait for the Qwen async measurement
until grep -q "END   async rc" "$S"; do sleep 30; done
QD=$(python -I $W/decide_async.py results_async/closed.jsonl 1.2)
echo "$(date -Is) DECISION qwen: $QD" >> "$S"
# 0b. Llama check at its H*=1.6
echo "$(date -Is) START async_llama: closed llama D10 n1 all ds eagle3 + hedge K=2 {sync,async} H*=1.6 g5 p1 -> results_async_llama" >> "$S"
HSTARS=1.6 python $W/async_runs.py closed --model llama --depths 10 --n 1 --arms eagle3 hedge --groups 5 --passes 1 --out results_async_llama 2>&1 | tee "$L/async_llama.log"
echo "$(date -Is) END   async_llama rc=${PIPESTATUS[0]}" >> "$S"
LD=$(python -I $W/decide_async.py results_async_llama/closed.jsonl 1.6)
echo "$(date -Is) DECISION llama: $LD" >> "$S"
python -I -c "import json,sys; json.dump({'qwen':json.loads(sys.argv[1]),'llama':json.loads(sys.argv[2])}, open('$W/v3_decision.json','w'), indent=1)" "$QD" "$LD"
echo "$(date -Is) NOTE v3 settings: llama H*=1.6 qwen H*=1.2 K=2 sigma=0.75 async=$(python -I -c "import json;d=json.load(open('$W/v3_decision.json'));print({m:d[m]['use_async'] for m in d})")" >> "$S"
mkdir -p $OUT
# 1. W6
LA=$(python -I -c "import json;print(json.load(open('$W/v3_decision.json'))['llama']['use_async'])")
if [ "$LA" = "False" ]; then
  python -I -c "
import json
rows=[l for l in open('results_round3_v2/closed.jsonl') if l.strip() and json.loads(l)['model']=='llama']
open('$OUT/closed.jsonl','a').writelines(rows); print(len(rows))" > /tmp/claude-0/s/210702779728/scratchpad/ncopied 
  echo "$(date -Is) W6 llama: old gate chosen; copied $(cat /tmp/claude-0/s/210702779728/scratchpad/ncopied) llama rows (H*=1.6 K=2 sync) from results_round3_v2 instead of rerunning" >> "$S"
else
  step w6_llama_T0 closed --model llama --depths 10 --arms eagle3 echo hedge --n 1
fi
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
# 4. W4
RATES=$(python -I - 2>>"$S" <<'PY'
import json, sys
rows=[json.loads(l) for l in open("results_round3_v3/closed.jsonl") if l.strip()]
sel=[r for r in rows if r["arm"]=="eagle3" and r["n"]==64 and r["depth"]==10 and r["dataset"]=="gsm8k" and r["wall"]]
lam=sum(64/r["wall"] for r in sel)/len(sel)
print(f"lambda_sat={lam!r} from {len(sel)} rows", file=sys.stderr)
print(" ".join(repr(f*lam) for f in (0.25,0.5,0.75,1.0,1.25)))
PY
)
echo "$(date -Is) W4 rates: $RATES" >> "$S"
step w4_openloop openloop --model llama --depths 10 --arms nospec eagle3 echo hedge --rates $RATES --num-requests 400 --reps 2 --max-new-tokens 256
echo "$(date -Is) ALL DONE v3" >> "$S"
