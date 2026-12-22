"""Real-model check for gate G2 under the ~18:30 memory deviation: with old = current log-probs
(delta == 0), sweep 1a (g_ep) and sweep 1b (g_turn) run as separate forwards. G2 needs
D_turn <= 1e-5, which is below the gradient change caused by different batch shapes (G1: 1.4e-5;
validate_accum real: 2.2e-5). So the two sweeps must be run-to-run deterministic for equal shapes.
This computes g_ep twice and g_turn once on the first n episodes of minibatch 0 (4 threads).
It also computes g_diff = J^T (c_turn - c_ep), the gradient of the credit difference alone, to
test whether D_turn at delta == 0 is the credits' fp32 rounding carried through J^T (then
||g_diff|| / ||g_ep|| ~ D_turn and g_turn - g_ep ~ g_diff), not a difference between the sweeps.
Usage: determinism_real.py [n]"""
import os, sys, json
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("E6_THREADS", "4")
import replay_q as Q
n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
eps, mbs, model = Q.setup()
mb = Q.R.MB(eps, mbs[0].idx[:n], Q.R.advantages(eps), "full")
with torch.no_grad():
    cur = Q.R.all_logp(model, mb)
c_ep, z_ep, _ = Q.R.credit("episode", cur, cur, mb)
c_tu, z_tu, _ = Q.R.credit("turn", cur, cur, mb)
tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"det_{os.getpid()}.pt"
a = Q.grads_over_mbs(model, mb, {"ep": c_ep}, ["ep"])[0]["ep"]; torch.save(a, tmp); del a
b = Q.grads_over_mbs(model, mb, {"ep": c_ep}, ["ep"])[0]["ep"]
a = torch.load(tmp)
out = {"episodes": n, "threads": Q.THREADS, "TOK": Q.TOK, "credit_ep_eq_turn_maxabs": float((c_ep - c_tu).abs().max()),
       "g_ep_run1_vs_run2_bitwise_equal": bool(torch.equal(a, b)), "g_ep_run1_vs_run2_rel": Q.dist64(a, b) / Q.norm64(a)}
del b
g_tu = Q.grads_over_mbs(model, mb, {"turn": c_tu})[0]["turn"]
out["D_turn_delta0"] = Q.dist64(g_tu, a) / Q.norm64(a)
dlt = g_tu.sub_(a); del g_tu  # g_turn - g_ep, in place
torch.save(dlt, tmp); del dlt
dc = c_tu - c_ep
out["credit_rel_diff"] = float(dc.double().norm() / c_ep.double().norm())
g_d = Q.grads_over_mbs(model, mb, {"d": dc})[0]["d"]
out["D_lin"] = Q.norm64(g_d) / Q.norm64(a)
del a
dlt = torch.load(tmp)
out["cos(g_turn - g_ep, g_diff)"] = Q.cos64(dlt, g_d)
out["rel(g_turn - g_ep, g_diff)"] = Q.dist64(dlt, g_d) / Q.norm64(g_d)
del dlt, g_d
out["peak_rss_GB"] = Q.peak_rss_gb()
tmp.unlink()
print(json.dumps(out, indent=1))
