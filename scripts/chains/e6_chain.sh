#!/bin/bash
# E6 sequence (experiments/e6_qwen_replay/PROTOCOL.md):
#   equiv (gate G1) -> traj 1e-6 -> measure 1e-6 -> traj 1e-5 -> measure 1e-5.
# A step whose output exists is skipped; traj and measure resume from their checkpoints.
# Yield rule: while E4's chain is still running, E6 must not compete for memory with E4's
# high-memory stages. If one of them starts, the E6 step in progress is stopped (it resumes from
# its last checkpoint later) and this script exits. Re-launch after E4 is done with E6_THREADS=4.
cd "$(dirname "$0")/../.."
L=experiments/e6_qwen_replay/chain.log
R=experiments/e6_qwen_replay/results
T=${E6_THREADS:-1}
HIGHMEM='replay.py (numerics|baseline) full'

step() {  # usage: step <output> <args...>
  out=$1; shift
  if [ -f "$out" ]; then echo "=== $* skip (exists) $(date -u +%T)" >> $L; return 0; fi
  if pgrep -f "$HIGHMEM" > /dev/null; then echo "=== $* not started: E4 high-memory stage running $(date -u +%T)" >> $L; exit 3; fi
  echo "=== $* start $(date -u +%T) threads $T" >> $L
  E6_THREADS=$T nice -n "${E6_NICE:-19}" .venv/bin/python experiments/e6_qwen_replay/replay_q.py "$@" >> experiments/e6_qwen_replay/replay.log 2>&1 &
  pid=$!
  while kill -0 $pid 2> /dev/null; do
    if pgrep -f "$HIGHMEM" > /dev/null; then
      kill $pid; wait $pid
      echo "=== $* yielded to E4 (stopped; resumes from checkpoint) $(date -u +%T)" >> $L
      exit 3
    fi
    sleep 5
  done
  wait $pid; rc=$?
  echo "=== $* exit $rc $(date -u +%T)" >> $L
  return $rc
}

step $R/equiv.json equiv || exit 1
.venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('$R/equiv.json'))['pass'] else 1)" \
  || { echo "=== G1 failed: stop $(date -u +%T)" >> $L; exit 1; }
step $R/traj_lr1e-06.json traj 1e-6 || exit 1
step $R/measure_lr1e-06.json measure 1e-6 || exit 1
step $R/traj_lr1e-05.json traj 1e-5 || exit 1
step $R/measure_lr1e-05.json measure 1e-5 || exit 1
echo "=== E6 done $(date -u +%T)" >> $L
