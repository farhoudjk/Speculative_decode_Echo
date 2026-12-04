#!/usr/bin/env bash
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"
echo "$(date -Is) START async: closed qwen D6 n1 all ds eagle3 + hedge K=2 {sync,async} x H*={2.2,1.2} g5 p1 -> results_async" >> "$S"
HSTARS=2.2,1.2 python /home/ubuntu/sglang_work/async_runs.py closed --model qwen --depths 6 --n 1 --arms eagle3 hedge --groups 5 --passes 1 --out results_async 2>&1 | tee "$L/async.log"
echo "$(date -Is) END   async rc=${PIPESTATUS[0]}" >> "$S"
