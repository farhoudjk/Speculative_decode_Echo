#!/usr/bin/env bash
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"
echo "$(date -Is) START qcal2: closed qwen D6 n1 all ds eagle3 + hedge H*=1.2 K=2,4 g5 p1 -> results_qcal2" >> "$S"
HSTARS=1.2 python /home/ubuntu/sglang_work/hsweep_runs.py closed --model qwen --depths 6 --n 1 --arms eagle3 hedge --K 2 4 --groups 5 --passes 1 --out results_qcal2 2>&1 | tee "$L/qcal2.log"
echo "$(date -Is) END   qcal2 rc=${PIPESTATUS[0]}" >> "$S"
