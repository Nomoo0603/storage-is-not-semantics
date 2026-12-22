#!/usr/bin/env bash
# E7 pilot chain 2 (exploratory): after calibration -> theta_0 gate (in-process old log-probs),
# unbatched and batched VJP timing/memory -> choose mid lambda -> decomposition gate -> pilot pass.
cd "$(dirname "$0")/../.."
L=experiments/e7_batch_scaling/logs/chain_pilot2.log
while pgrep -f "drift.py calibrate" > /dev/null; do sleep 20; done
export PYTHONPATH=experiments/e7_batch_scaling
export E7_THREADS=3  # one core is left to a single rollout worker collecting confA during the pilot pass
for B in 0 1; do
  .venv/bin/python -c "
import e7, json, resource
d = e7.run('pilot', None, 'gate_theta0_b$B', n_groups=2, batched=bool($B))
for l in open(d/'groups.jsonl'):
    r = json.loads(l)
    off = max(abs(x) for row in r['gram'][1:] for x in row[1:])
    print('gate theta0 batched=$B group', r['i'], 'secs', round(r['secs'],1), 'recon_eq', r['recon_credit_bitwise_equal'], 'max |<Delta,Delta>|', off, 'D_c', r['D_c'], 'recon_param_rel', r.get('recon_param_rel_diff'), 'batched_vs_single', r.get('batched_vs_single_rel_diff'))
print('maxrss_GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
json.dump({'maxrss_GB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 'secs': [json.loads(l)['secs'] for l in open(d/'groups.jsonl')]}, open(d/'cost.json', 'w'))
" >> $L 2>&1; echo "=== gate batched=$B exit $? $(date -u +%T)" >> $L
done
CAL_TAG=_fine .venv/bin/python experiments/e7_batch_scaling/drift.py calibrate pilot 128 1.5e-7 >> $L 2>&1; echo "=== fine calibration exit $? $(date -u +%T)" >> $L
LAM=$(.venv/bin/python -c "
import json; R = 'experiments/e7_batch_scaling/runs/'
c = json.load(open(R + 'calibration_pilot.json')) + json.load(open(R + 'calibration_pilot_fine.json'))
print(min(c, key=lambda r: abs(r['clip_episode_all'] - 0.20))['lam'])")
echo "=== mid lambda $LAM" >> $L
.venv/bin/python experiments/e7_batch_scaling/drift.py theta $LAM >> $L 2>&1
TH=experiments/e7_batch_scaling/runs/theta_lam$(.venv/bin/python -c "print(f'{float(\"$LAM\"):g}')").pt
.venv/bin/python experiments/e7_batch_scaling/gate_decomp.py pilot $TH 4 >> $L 2>&1; echo "=== decomp exit $? $(date -u +%T)" >> $L
BATCH=$(.venv/bin/python -c "
import json
R = 'experiments/e7_batch_scaling/runs/'
try:
    a, b = json.load(open(R + 'gate_theta0_b0/cost.json')), json.load(open(R + 'gate_theta0_b1/cost.json'))
    ok = sum(b['secs']) < 0.8 * sum(a['secs']) and b['maxrss_GB'] < 11.5
except Exception:
    ok = False
print('--batched' if ok else '')")
echo "=== pilot vjp mode: '${BATCH:-single}'" >> $L
# confA rollouts (no gradients) on the spare core while the pilot pass runs; resumable
setsid nohup .venv/bin/python experiments/e7_batch_scaling/collect.py confA 384 full 1 >> experiments/e7_batch_scaling/logs/collect_confA.log 2>&1 &
echo "=== confA collector started $(date -u +%T)" >> $L
.venv/bin/python experiments/e7_batch_scaling/e7.py pilot pilot_mid --theta $TH $BATCH >> $L 2>&1; echo "=== pilot exit $? $(date -u +%T)" >> $L
