"""verl's real compute_policy_loss_gspo on the E4 GPT-2 arrays (framework behaviour on real data).

For each saved evaluation point it builds three layouts of the same 64 episodes:
  * episode rows (one row per episode: what the declared GSPO objective means);
  * turn rows (one row per model turn: step-wise storage, verl's default behaviour);
  * turn rows + the correction (episode_log_ratio from compute_episode_log_ratio).
It calls the patched verl worktree; its default path is bitwise identical to verl 6e278ed7
(correction/test_verl_episode_ratio.py). Credits are dL/dlog_prob by autograd. Aggregation:
token-mean (verl's default), with each row's advantage = its episode's GRPO advantage.

  .venv/bin/python experiments/e4_gpt2_replay/verl_on_arrays.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "correction"))
sys.path.insert(0, str(REPO))
from test_verl_episode_ratio import PATCHED, _load  # noqa: E402

RES = HERE / "results"


def layout(a, rows_of_token, old):
    rid, inv = torch.unique(rows_of_token, return_inverse=True)
    R = len(rid)
    counts = torch.bincount(inv)
    T = int(counts.max())
    pos = torch.zeros_like(inv)
    seen = torch.zeros(R, dtype=torch.long)
    for i, r in enumerate(inv.tolist()):
        pos[i] = seen[r]
        seen[r] += 1
    O = torch.zeros(R, T, dtype=torch.float64)
    Lp = torch.zeros(R, T, dtype=torch.float64)
    M = torch.zeros(R, T, dtype=torch.float64)
    Adv = torch.zeros(R, T, dtype=torch.float64)
    ep_of_row = torch.zeros(R, dtype=torch.long)
    O[inv, pos] = old.double()
    Lp[inv, pos] = a["cur"].double()
    M[inv, pos] = 1
    Adv[inv, pos] = a["A"][a["ep"]].double()
    ep_of_row[inv] = a["ep"]
    return O, Lp, M, Adv, inv, pos, ep_of_row


def credits(ca, cfg, a, rows_of_token, old, corrected):
    O, Lp, M, Adv, inv, pos, ep_of_row = layout(a, rows_of_token, old)
    leaf = Lp.clone().requires_grad_(True)
    kw = {}
    if corrected:
        kw["episode_log_ratio"] = ca.compute_episode_log_ratio(leaf.detach(), O, M, ep_of_row)
    loss, met = ca.compute_policy_loss_gspo(O, leaf, Adv, M, loss_agg_mode="token-mean", config=cfg, **kw)
    (g,) = torch.autograd.grad(loss, leaf)
    return g[inv, pos], met["actor/pg_clipfrac"]


def main():
    ca, cfg = _load(PATCHED)
    out, L = [], ["| point | old | verl clipfrac episode rows / turn rows | D_c(turn rows, episode rows) | D_c(turn rows + correction, episode rows) |",
                  "|---|---|---|---|---|"]
    for p in sorted((RES / "arrays").glob("*.pt")):
        a = torch.load(p, weights_only=False)
        for m in ("recompute", "rollout"):
            old = a["old_recompute"] if m == "recompute" else a["old_rollout"]
            c_ep, cf_ep = credits(ca, cfg, a, a["ep"], old, False)
            c_tu, cf_tu = credits(ca, cfg, a, a["units"]["turn"], old, False)
            c_fx, _ = credits(ca, cfg, a, a["units"]["turn"], old, True)
            n0 = c_ep.norm()
            r = {"point": p.stem, "old": m, "clipfrac_ep": cf_ep, "clipfrac_turn": cf_tu,
                 "Dc_turn": float((c_tu - c_ep).norm() / n0) if n0 > 0 else None,
                 "Dc_corrected": float((c_fx - c_ep).norm() / n0) if n0 > 0 else None}
            out.append(r)
            L.append(f"| {p.stem} | {m} | {cf_ep:.3f} / {cf_tu:.3f} | {r['Dc_turn']:.4g} | {r['Dc_corrected']:.3g} |")
    (RES / "verl_on_arrays.json").write_text(json.dumps(out, indent=1))
    (RES / "VERL_ON_ARRAYS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
