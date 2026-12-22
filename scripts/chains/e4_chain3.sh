#!/bin/bash
# E4 chain after deviation 3 (PROTOCOL.md): waits for the running full 1e-5 (pid given as $1).
cd /home/user/unitprobe
L=experiments/e4_gpt2_replay/chain.log
while kill -0 "$1" 2>/dev/null; do sleep 30; done
echo "=== full 1e-5 (pid $1) ended $(date -u +%H:%M:%S); results file: $(ls experiments/e4_gpt2_replay/results/full_lr1e-05.json 2>/dev/null || echo MISSING)" >> $L
run() {  # env-prefixed args
  tag=$(echo "$*" | tr ' ' '_')
  echo "=== $* start $(date -u +%H:%M:%S)" >> $L
  env $E .venv/bin/python experiments/e4_gpt2_replay/replay.py "$@" > experiments/e4_gpt2_replay/replay_$tag.log 2>&1
  echo "=== $* exit $? $(date -u +%H:%M:%S)" >> $L
}
E="E4_PARAM_MODES=recompute E4_CHUNK=6"
run compact 1e-5
run full 1e-6
run compact 1e-6
E=""
run numerics full
run baseline full 1e-5
E="E4_PARAM_MODES=recompute E4_CHUNK=6"
run baseline compact 1e-5
run baseline full 1e-6
run baseline compact 1e-6
echo "=== chain3 done $(date -u +%H:%M:%S)" >> $L
