#!/usr/bin/env bash
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"
echo "$(date -Is) START ovh: closed qwen D6 n1 all ds eagle3 echo hedge hedge_noecho (H*=2.2 never fires, K=2) g5 p1 -> results_ovh" >> "$S"
H_STAR=2.2 python /home/ubuntu/sglang_work/r3h.py closed --model qwen --depths 6 --n 1 --arms eagle3 echo hedge hedge_noecho --groups 5 --passes 1 --out results_ovh 2>&1 | tee "$L/ovh.log"
echo "$(date -Is) END   ovh rc=${PIPESTATUS[0]}" >> "$S"
