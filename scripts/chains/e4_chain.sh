#!/bin/bash
cd /home/user/unitprobe
for args in "full 1e-5" "full 1e-6" "compact 1e-5" "compact 1e-6" "numerics full"; do
  tag=$(echo $args | tr ' ' '_')
  echo "=== $args start $(date -u +%H:%M:%S)" >> experiments/e4_gpt2_replay/chain.log
  .venv/bin/python experiments/e4_gpt2_replay/replay.py $args > experiments/e4_gpt2_replay/replay_$tag.log 2>&1
  echo "=== $args exit $? $(date -u +%H:%M:%S)" >> experiments/e4_gpt2_replay/chain.log
done
