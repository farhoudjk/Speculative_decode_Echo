#!/usr/bin/env bash
# Orchestrates the full N=1 final-experiments round: for each server mode
# (gate [depth8-launched, covers entropy_gate/v4/v5/v6 via control-file
# switch], depth2 [genuine static depth-2], nospec [genuine no-spec]),
# launch the matching server, wait for /health, run final_experiments_n1.py
# across all 5 datasets, then kill the server and move to the next mode.
#
# depth8 itself is measured as a side effect of launching the "gate" mode
# server (same launch script, launch_server_llama33_70b.sh) with
# --server-mode depth8 run once per dataset before the gate arms.
set -e

REPO=/workspace/projects/Speculative_decode_Echo
VENV=/root/venvs/sglang_env/bin/activate
LOGDIR=/root/logs
DATASETS=(humaneval gsm8k alpaca cnn_dailymail mtbench)

wait_healthy() {
  local tries=0
  until curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health --max-time 5 | grep -q 200; do
    tries=$((tries+1))
    if [ "$tries" -gt 60 ]; then
      echo "FATAL: server did not become healthy after 5 minutes" >&2
      exit 1
    fi
    sleep 5
  done
}

kill_server() {
  pkill -9 -f "sglang.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::scheduler" 2>/dev/null || true
  pkill -9 -f "sglang::detokenizer" 2>/dev/null || true
  sleep 3
}

run_mode() {
  local server_mode=$1
  local launch_script=$2
  echo "=== launching $launch_script for server-mode=$server_mode ==="
  kill_server
  source "$VENV"
  cd "$REPO"
  nohup bash "$launch_script" > "$LOGDIR/final_exp_${server_mode}_launch.log" 2>&1 &
  disown
  wait_healthy
  echo "=== server healthy, running final_experiments_n1.py --server-mode $server_mode ==="
  for ds in "${DATASETS[@]}"; do
    echo "--- dataset=$ds server-mode=$server_mode ---"
    python3 scripts/final_experiments_n1.py --server-mode "$server_mode" --dataset "$ds" \
      2>&1 | tee -a "$LOGDIR/final_exp_${server_mode}_${ds}.log"
  done
}

# 1. depth8 + gate arms (entropy_gate/v4/v5/v6) share the SAME depth8-
# launched server -- launch once, measure both server-modes against it,
# no redundant reload.
echo "=== launching launch_server_llama33_70b.sh for depth8 + gate ==="
kill_server
source "$VENV"
cd "$REPO"
nohup bash launch_server_llama33_70b.sh > "$LOGDIR/final_exp_depth8_launch.log" 2>&1 &
disown
wait_healthy
for ds in "${DATASETS[@]}"; do
  echo "--- dataset=$ds server-mode=depth8 ---"
  python3 scripts/final_experiments_n1.py --server-mode depth8 --dataset "$ds" \
    2>&1 | tee -a "$LOGDIR/final_exp_depth8_${ds}.log"
done
for ds in "${DATASETS[@]}"; do
  echo "--- dataset=$ds server-mode=gate ---"
  python3 scripts/final_experiments_n1.py --server-mode gate --dataset "$ds" \
    2>&1 | tee -a "$LOGDIR/final_exp_gate_${ds}.log"
done

# 2. genuine static depth-2
run_mode "depth2" "launch_server_llama33_70b_depth2.sh"

# 3. genuine no-spec baseline
run_mode "nospec" "launch_server_llama33_70b_nospec.sh"

kill_server
echo "=== ALL DONE ==="
