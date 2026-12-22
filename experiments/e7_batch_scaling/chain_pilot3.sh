#!/usr/bin/env bash
# E7 pilot chain 3 (exploratory). Replaces chain 2 after the batched-VJP gate was OOM-killed
# (unbatched peak 13.3 GB of 14.3): nothing runs alongside a gradient pass, VJPs stay unbatched.
# fine calibration (started by chain 2) -> theta_0 gate with warm-up forward -> mid lambda ->
# decomposition gate -> pilot pass.
cd "$(dirname "$0")/../.."
L=experiments/e7_batch_scaling/logs/chain_pilot3.log
while pgrep -f "drift.py calibrate" > /dev/null; do sleep 15; done
export PYTHONPATH=experiments/e7_batch_scaling
.venv/bin/python -c "
import e7, json, resource
d = e7.run('pilot', None, 'gate_theta0_warm', n_groups=2)
for l in open(d/'groups.jsonl'):
    r = json.loads(l)
    off = max(abs(x) for row in r['gram'][1:] for x in row[1:])
    print('gate theta0 warm group', r['i'], 'secs', round(r['secs'],1), 'recon_eq', r['recon_credit_bitwise_equal'], 'recon_rel', r['recon_credit_rel_diff'], 'max |<Delta,Delta>|', off, 'G_norm2', r['gram'][0][0], 'D_c', r['D_c'], 'recon_param_rel', r.get('recon_param_rel_diff'))
print('maxrss_GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
" >> $L 2>&1; echo "=== gate warm exit $? $(date -u +%T)" >> $L
LAM=$(.venv/bin/python -c "
import json; R = 'experiments/e7_batch_scaling/runs/'
c = json.load(open(R + 'calibration_pilot.json')) + json.load(open(R + 'calibration_pilot_fine.json'))
print(min(c, key=lambda r: abs(r['clip_episode_all'] - 0.20))['lam'])")
echo "=== mid lambda $LAM" >> $L
.venv/bin/python experiments/e7_batch_scaling/drift.py theta $LAM >> $L 2>&1
TH=experiments/e7_batch_scaling/runs/theta_lam$(.venv/bin/python -c "print(f'{float(\"$LAM\"):g}')").pt
.venv/bin/python experiments/e7_batch_scaling/gate_decomp.py pilot $TH 4 >> $L 2>&1; echo "=== decomp exit $? $(date -u +%T)" >> $L
.venv/bin/python -c "
import resource, sys
sys.argv = ['e7.py', 'pilot', 'pilot_mid', '--theta', '$TH']
import runpy; runpy.run_path('experiments/e7_batch_scaling/e7.py', run_name='__main__')
print('maxrss_GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
" >> $L 2>&1; echo "=== pilot exit $? $(date -u +%T)" >> $L
