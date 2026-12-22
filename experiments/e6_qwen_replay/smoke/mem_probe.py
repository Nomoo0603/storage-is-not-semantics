"""[Record of a probe of the 18:20 code: it reads Q.SUB (E6_SUB), which the ~18:30 change removed.]
Peak-memory probe for grads_over_mbs on the real model: sweep-1 configuration (credits ep+turn,
per-micro-batch norm for ep) on the first n episodes of minibatch 0. Usage: mem_probe.py n"""
import os, sys, json
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_q as Q
def hwm():
    for l in open("/proc/self/status"):
        if l.startswith("VmHWM"): return round(int(l.split()[1]) / 1e6, 2)
n = int(sys.argv[1])
eps, mbs, model = Q.setup(); h0 = hwm()
mb = Q.R.MB(eps, mbs[0].idx[:n], Q.R.advantages(eps), "full")
with torch.no_grad():
    cur = Q.R.all_logp(model, mb)
h1 = hwm()
old = cur + 1e-3 * torch.randn(cur.shape, generator=torch.Generator().manual_seed(2))
cred = {"ep": Q.R.credit("episode", cur, old, mb)[0], "turn": Q.R.credit("turn", cur, old, mb)[0]}
g, sq = Q.grads_over_mbs(model, mb, cred, ["ep"]); h2 = hwm()
print(json.dumps({"episodes": n, "SUB": Q.SUB, "threads": Q.THREADS, "peak_after_load_GB": h0, "peak_after_nograd_fwd_GB": h1,
                  "peak_after_sweep1_GB": h2, "g_ep_norm": Q.norm64(g["ep"]), "sq_ep": sq["ep"]}, indent=1))
