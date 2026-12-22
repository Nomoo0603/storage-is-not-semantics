#!/bin/bash
# E4 chain after deviation 4 (PROTOCOL.md): resumable; a condition whose JSON exists is skipped,
# an interrupted one resumes from its checkpoint. Safe to re-launch after a container reboot.
cd "$(dirname "$0")/../.."
L=experiments/e4_gpt2_replay/chain.log
R=experiments/e4_gpt2_replay/results
run() {  # usage: run <json> <args...>; env from $E
  out=$1; shift
  if [ -f "$R/$out" ]; then echo "=== $* skip (exists) $(date -u +%H:%M:%S)" >> $L; return; fi
  tag=$(echo "$*" | tr ' ' '_')
  echo "=== $* start $(date -u +%H:%M:%S) env[$E]" >> $L
  env $E nice -n 2 .venv/bin/python experiments/e4_gpt2_replay/replay.py "$@" >> experiments/e4_gpt2_replay/replay_$tag.log 2>&1
  echo "=== $* exit $? $(date -u +%H:%M:%S)" >> $L
}
E="E4_RESUME=1"
run full_lr1e-05.json full 1e-5
E="E4_RESUME=1 E4_PARAM_MODES=recompute E4_CHUNK=6"
run compact_lr1e-05.json compact 1e-5
run full_lr1e-06.json full 1e-6
run compact_lr1e-06.json compact 1e-6
E="E4_RESUME=1"
run numerics_full.json numerics full
run baseline_full_lr1e-05.json baseline full 1e-5
E="E4_RESUME=1 E4_PARAM_MODES=recompute E4_CHUNK=6"
run baseline_compact_lr1e-05.json baseline compact 1e-5
run baseline_full_lr1e-06.json baseline full 1e-6
run baseline_compact_lr1e-06.json baseline compact 1e-6
echo "=== chain4 done $(date -u +%H:%M:%S)" >> $L
