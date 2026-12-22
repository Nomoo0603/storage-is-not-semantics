"""E7 gate: the per-group decomposition is the minibatch objective.

  .venv/bin/python experiments/e7_batch_scaling/gate_decomp.py <pool> <theta.pt> [n_groups]

E7 estimates everything from per-group gradients X_g and assumes that the gradient of one
minibatch of n complete groups is their mean, g(B) = (1/n) sum_g X_g (seq-mean-token-mean over
episodes, GRPO advantages within each group). This computes, at the given theta, the episode-unit
and turn-unit gradients of one joint minibatch of n groups with E4's code path (one loss over all
n*8 episodes) and compares them with the mean of the per-group gradients. Exact in real
arithmetic; the report is the fp32 relative difference.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7  # noqa: E402
from e7 import R4  # noqa: E402

pool, theta = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
torch.set_num_threads(4)
groups, mode = e7.load_pool(pool)
groups = groups[:n]
R4.set_prefix([e for es in groups for e in es])
model = e7.load_model()
olds = [None] * n
with torch.no_grad():
    mbs = [e7.group_mb(es, mode, pool) for es in groups]
    olds = [R4.all_logp(model, mb) for mb in mbs]
model.load_state_dict(torch.load(theta))
per = {"episode": None, "turn": None}
for mb, old in zip(mbs, olds):
    with torch.no_grad():
        cur = R4.all_logp(model, mb)
    cs = [R4.credit(u, cur, old, mb)[0] for u in per]
    for u, v in zip(per, e7.vjps(model, mb, cs)):
        per[u] = v.double() if per[u] is None else per[u] + v.double()
per = {u: v / n for u, v in per.items()}
es_all = [e for es in groups for e in es]
adv = [a for es in groups for a in R4.advantages(es)]  # GRPO: advantages within each group
mbj = R4.MB(es_all, list(range(len(es_all))), adv, mode)
old_j = torch.cat(olds)
with torch.no_grad():
    cur_j = R4.all_logp(model, mbj)
out = {"pool": pool, "theta": theta, "groups": n}
cj = [R4.credit(u, cur_j, old_j, mbj)[0] for u in per]
for u, v in zip(per, e7.vjps(model, mbj, cj)):
    out[f"{u}_rel_diff_joint_vs_mean_of_groups"] = float((v.double() - per[u]).norm() / per[u].norm())
out["logp_joint_equals_concat_per_group"] = bool(torch.equal(cur_j, torch.cat([R4.all_logp(model, mb) for mb in mbs])))
print(json.dumps(out, indent=1))
(Path(__file__).resolve().parent / "runs" / "gate_decomp.json").write_text(json.dumps(out, indent=1))
