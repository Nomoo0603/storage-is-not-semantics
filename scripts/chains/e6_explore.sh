#!/bin/bash
cd /home/user/unitprobe
L=experiments/e6_qwen_replay/chain.log
for step in "traj 3e-8" "measure 3e-8"; do
  echo "=== $step (amendment 3) start $(date -u +%T) threads 4" >> $L
  E6_THREADS=4 nice -n 5 .venv/bin/python experiments/e6_qwen_replay/replay_q.py $step >> experiments/e6_qwen_replay/replay_explore.log 2>&1
  rc=$?; echo "=== $step (amendment 3) exit $rc $(date -u +%T)" >> $L
  [ $rc -eq 0 ] || exit $rc
done
echo "=== amendment 3 arm done $(date -u +%T)" >> $L
echo "=== E4 resumed after E6 amendment 3 arm $(date -u +%T)" >> experiments/e4_gpt2_replay/chain.log
exec ./scripts/chains/e4_chain4.sh
