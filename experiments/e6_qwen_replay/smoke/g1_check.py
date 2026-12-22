"""Why G1 reports max |d log p| = 0.0: check that the prefix-shared and full forwards are distinct
computations that agree bitwise on this batch but not across batch compositions (real Qwen weights)."""
import sys, os, torch
os.environ["E6_THREADS"] = "1"
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import replay_q as Q
torch.set_num_threads(1)
eps, mbs, model = Q.setup()
R = Q.R
mb3 = R.MB(eps, mbs[0].idx[:3], R.advantages(eps), "full")
rows3 = R.mb_rows(mb3, 0)
lens = [len(r[0]) for r in rows3]
print("row lengths", lens, "prefix", len(R.PREFIX))
with torch.no_grad():
    a = Q.forward_logp_q(model, rows3[:2], False)        # shared, 2 rows
    b = Q.forward_logp_q_full(model, rows3[:2], False)   # full, 2 rows
    c = Q.forward_logp_q_full(model, rows3, False)[: a.numel()]  # full, 3 rows (different pad width)
    d = Q.forward_logp_q(model, rows3, False)[: a.numel()]       # shared, 3 rows
    e = Q.forward_logp_q_full(model, rows3[:1], False)           # full, 1 row, no padding
print("shared2 vs full2 max|d|", float((a - b).abs().max()), "equal", torch.equal(a, b))
print("full3 vs full2   max|d|", float((c - b).abs().max()))
print("shared3 vs shared2 max|d|", float((d - a).abs().max()))
print("full1 vs full2 (row 0) max|d|", float((e - b[: e.numel()]).abs().max()))
print("mean |logp|", float(a.abs().mean()))
