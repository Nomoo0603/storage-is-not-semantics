"""[Record of a probe of the 18:20 code: it reads Q.SUB (E6_SUB), which the ~18:30 change removed.]
Activation + backward-temporary memory of one forward/backward on the real model, per sub-batch
size, on the longest episodes of a minibatch. Only one 2 GB accumulator is alive.
Usage: mem_act.py <minibatch> <n_longest> <SUB>"""
import os, sys, json
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_q as Q
def hwm():
    for l in open("/proc/self/status"):
        if l.startswith("VmHWM"): return int(l.split()[1]) / 1e6
def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"): return int(l.split()[1]) / 1e6
k, n = int(sys.argv[1]), int(sys.argv[2])
eps, mbs, model = Q.setup()
P = len(Q.R.PREFIX)
rows = mbs[k].rows
L = [len(r[0]) - P for r in rows]
order = sorted(range(len(rows)), key=lambda i: -L[i])[:n]
idx = [mbs[k].idx[i] for i in order]
mb = Q.R.MB(eps, idx, Q.R.advantages(eps), "full")
cred = {"ep": torch.randn(sum(len(p) for _, p in mb.rows), generator=torch.Generator().manual_seed(0))}
# credits must follow the MB's token order; any values serve for a memory probe
base = rss()
g, _ = Q.grads_over_mbs(model, mb, cred)
print(json.dumps({"minibatch": k, "suffix_lens": sorted([len(r[0]) - P for r in mb.rows], reverse=True), "SUB": Q.SUB,
                  "rss_before_GB": round(base, 2), "peak_GB": round(hwm(), 2),
                  "peak_minus_before_minus_one_accumulator_GB": round(hwm() - base - 1.98, 2)}))
