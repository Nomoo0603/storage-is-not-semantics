#!/usr/bin/env bash
# E7 pilot chain (exploratory): waits for the rollout collector, then
# drift direction -> theta_0 identity gate (2 groups) -> drift calibration on the pilot pool.
cd "$(dirname "$0")/../.."
L=experiments/e7_batch_scaling/logs/chain_pilot.log
while pgrep -f "e7_batch_scaling/collect.py" > /dev/null; do sleep 20; done
echo "=== collection finished $(date -u +%T)" >> $L
export PYTHONPATH=experiments/e7_batch_scaling
.venv/bin/python experiments/e7_batch_scaling/drift.py direction >> $L 2>&1; echo "=== direction exit $? $(date -u +%T)" >> $L
.venv/bin/python -c "
import e7, json
d = e7.run('pilot', None, 'gate_theta0', n_groups=2)
for l in open(d/'groups.jsonl'):
    r = json.loads(l)
    off = max(abs(x) for row in r['gram'][1:] for x in row[1:])
    print('gate theta0 group', r['i'], 'secs', round(r['secs'],1), 'recon_eq', r['recon_credit_bitwise_equal'], 'max |<Delta,Delta>|', off, 'D_c', r['D_c'], 'recon_param_rel', r.get('recon_param_rel_diff'))
" >> $L 2>&1; echo "=== gate exit $? $(date -u +%T)" >> $L
.venv/bin/python experiments/e7_batch_scaling/drift.py calibrate pilot 128 5e-8 1e-7 2e-7 3e-7 5e-7 7e-7 1e-6 1.5e-6 2e-6 >> $L 2>&1; echo "=== calibrate exit $? $(date -u +%T)" >> $L
