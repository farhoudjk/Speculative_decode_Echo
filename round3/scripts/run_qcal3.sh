#!/usr/bin/env bash
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"
echo "$(date -Is) START qcal3: closed qwen D6 n1 all ds eagle3 + hedge H*=1.2 K=2 sigma=0,0.5,0.75 g5 p1 -> results_qcal3" >> "$S"
HSTARS=1.2 python /home/ubuntu/sglang_work/hsweep_runs.py closed --model qwen --depths 6 --n 1 --arms eagle3 hedge --K 2 --sigma 0.0 0.5 0.75 --groups 5 --passes 1 --out results_qcal3 2>&1 | tee "$L/qcal3.log"
echo "$(date -Is) END   qcal3 rc=${PIPESTATUS[0]}" >> "$S"
