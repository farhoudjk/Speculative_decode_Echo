#!/usr/bin/env bash
# Qwen calibration (same procedure as Llama): entropy distribution + H* sweep, K=2, D6, n=1.
cd /home/ubuntu/projects/Speculative_decode_Echo || exit 1
source .venv/bin/activate
L=/home/ubuntu/sglang_work/logs; S="$L/status.txt"
echo "$(date -Is) START qcal_steplog: steplog qwen D6 n1 all ds eagle3 g2 p1 -> results_qcal" >> "$S"
python round3_runs.py steplog --model qwen --depths 6 --n 1 --arms eagle3 --groups 2 --passes 1 --out results_qcal 2>&1 | tee "$L/qcal_steplog.log"
echo "$(date -Is) END   qcal_steplog rc=${PIPESTATUS[0]}" >> "$S"
echo "$(date -Is) START qcal_hsweep: closed qwen D6 n1 all ds eagle3 + hedge K=2 H*=1.2,1.35,1.6,1.9,2.2 g5 p1 -> results_qcal" >> "$S"
HSTARS=1.2,1.35,1.6,1.9,2.2 python /home/ubuntu/sglang_work/hsweep_runs.py closed --model qwen --depths 6 --n 1 --arms eagle3 hedge --K 2 --groups 5 --passes 1 --out results_qcal 2>&1 | tee "$L/qcal_hsweep.log"
echo "$(date -Is) END   qcal_hsweep rc=${PIPESTATUS[0]}" >> "$S"
