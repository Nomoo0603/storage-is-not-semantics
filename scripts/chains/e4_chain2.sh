#!/bin/bash
cd /home/user/unitprobe
while kill -0 5432 2>/dev/null; do sleep 30; done
for args in "baseline full 1e-5" "baseline full 1e-6" "baseline compact 1e-5" "baseline compact 1e-6"; do
  tag=$(echo $args | tr ' ' '_')
  echo "=== $args start $(date -u +%H:%M:%S)" >> experiments/e4_gpt2_replay/chain.log
  .venv/bin/python experiments/e4_gpt2_replay/replay.py $args > experiments/e4_gpt2_replay/replay_$tag.log 2>&1
  echo "=== $args exit $? $(date -u +%H:%M:%S)" >> experiments/e4_gpt2_replay/chain.log
done
