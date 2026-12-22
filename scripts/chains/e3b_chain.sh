#!/bin/bash
cd /home/user/unitprobe
sleep 5
while pgrep -f "run_e3b.py screen" > /dev/null; do sleep 20; done
L=experiments/e3_calibration/results_e3b
if ! grep -q '"pass": true' $L/regime.json 2>/dev/null; then echo "no regime passed; stop" >> $L/chain.log; exit 0; fi
for st in tune eval analyze; do
  echo "=== $st start $(date -u +%T)" >> $L/chain.log
  E3_PROCS=${E3_PROCS:-1} nice -n 10 .venv/bin/python experiments/e3_calibration/run_e3b.py $st > $L/$st.log 2>&1
  echo "=== $st exit $? $(date -u +%T)" >> $L/chain.log
done
