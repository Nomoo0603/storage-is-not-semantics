"""Log-only audit: does the storage unit change GSPO's clip decisions and credits on *your* batch?

Given one logged training batch, this compares the GSPO objective with the sequence
statistic computed per storage row (what verl/slime/SkyRL do when an episode is stored as
several rows) against the same objective with the statistic computed per episode (the
declared GSPO objective for an episode-level reward). It needs no model, no GPU, and no
gradients through a network.
- Credits are c_t = dL/dlog_prob_t, by autograd on the loss as a function of the log-probs.
- Equal credits imply equal parameter gradients in every model (THEORY.md, Lemma 1).
- Unequal credits do not by themselves say how much the parameter gradient changes. For
  that, see E4.

The loss mirrors verl 6e278ed7 ``compute_policy_loss_gspo`` with ``loss_agg_mode="token-mean"``:
    log s_t = lp_t - sg(lp_t) + sg(m_u),  m_u = mean_{t in u}(lp - old),  clamp(log s, max=10)
    L = (1/T) sum_t max(-A_t s_t, -A_t clip(s_t, 1-eps_low, 1+eps_high))
tools/test_unit_audit.py checks the credits against verl's own function (float64, 1e-12).

Input: a .npz or torch .pt file of flat per-token arrays over the response tokens only:
  log_prob        [T] float   current-policy log-probs (theta at the loss)
  old_log_prob    [T] float   the log-probs the trainer uses as "old"
  rollout_log_prob[T] float   optional: inference-engine log-probs, used with --old rollout
  episode         [T] int     episode id of each token
  row             [T] int     storage row id of each token (e.g. one row per turn or segment)
  advantage       [T] float   or episode_advantage [n_episodes], indexed by episode id
Rows must not span episodes. Use --e4 to read E4's per-micro-batch array files directly;
rows are then (episode, turn) pairs.

    .venv/bin/python tools/unit_audit.py batch.npz [--eps-low 3e-4 --eps-high 4e-4] [--old rollout] [--json out.json]

Outputs, each for the row unit and the episode unit:
- the zeroed (clip-active) fraction, token-weighted and episode-weighted;
- the clip-decision mismatch fraction, over all tokens and over tokens with A != 0;
- the share of episodes with at least one mismatching token;
- D_c = ||c_row - c_ep|| / ||c_ep|| and the cosine between the two credit vectors;
- quantiles of |m_row - m_episode| over rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

GSPO_EPS = (3e-4, 4e-4)


def _t(x, dtype=None):
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))
    return t.to(dtype) if dtype is not None else t


def load(path, e4=False, old="old"):
    p = Path(path)
    if p.suffix == ".npz":
        d = dict(np.load(p))
    else:
        d = torch.load(p, map_location="cpu", weights_only=False)
    if e4:
        ep = _t(d["ep"], torch.long)
        turn = _t(d["turn"], torch.long)
        row = torch.unique(torch.stack([ep, turn], 1), dim=0, return_inverse=True)[1]
        d = {"log_prob": d["cur"], "old_log_prob": d["old_recompute"], "rollout_log_prob": d["old_rollout"],
             "episode": ep, "row": row, "episode_advantage": d["A"]}
    lp = _t(d["log_prob"], torch.float64)
    key = {"old": "old_log_prob", "rollout": "rollout_log_prob"}[old]
    if key not in d:
        raise KeyError(f"--old {old} needs field {key!r}")
    o = _t(d[key], torch.float64)
    ep = _t(d["episode"], torch.long)
    row = _t(d["row"], torch.long)
    if "advantage" in d:
        A = _t(d["advantage"], torch.float64)
    else:
        A = _t(d["episode_advantage"], torch.float64)[ep]
    return lp, o, ep, row, A


def _unit_mean(x, ids):
    """Per-token mean of x over each token's unit (ids need not be contiguous)."""
    _, inv = torch.unique(ids, return_inverse=True)
    s = torch.zeros(int(inv.max()) + 1, dtype=x.dtype).index_add_(0, inv, x)
    n = torch.bincount(inv).to(x.dtype)
    return (s / n)[inv]


def gspo_credit(lp, old, A, unit_ids, eps_low, eps_high):
    """Credits dL/dlp, clip-active mask and per-token unit statistic, for token-mean GSPO."""
    leaf = lp.clone().requires_grad_(True)
    m = _unit_mean(leaf.detach() - old, unit_ids)
    log_s = torch.clamp(leaf - leaf.detach() + m, max=10.0)
    s = torch.exp(log_s)
    l1 = -A * s
    l2 = -A * torch.clamp(s, 1 - eps_low, 1 + eps_high)
    loss = torch.maximum(l1, l2).sum() / lp.numel()
    (c,) = torch.autograd.grad(loss, leaf)
    sd = s.detach()
    zeroed = ((A > 0) & (sd > 1 + eps_high)) | ((A < 0) & (sd < 1 - eps_low)) | ((m > 10.0) & (A != 0))
    return c, zeroed, m


def check_rows(ep, row):
    _, inv = torch.unique(row, return_inverse=True)
    first = torch.full((int(inv.max()) + 1,), -1, dtype=torch.long)
    first[inv] = ep
    if not torch.equal(first[inv], ep):
        raise ValueError("a storage row spans more than one episode")


def audit(lp, old, ep, row, A, eps_low=GSPO_EPS[0], eps_high=GSPO_EPS[1]):
    check_rows(ep, row)
    c_r, z_r, m_r = gspo_credit(lp, old, A, row, eps_low, eps_high)
    c_e, z_e, m_e = gspo_credit(lp, old, A, ep, eps_low, eps_high)
    _, ep_inv = torch.unique(ep, return_inverse=True)
    n_ep = int(ep_inv.max()) + 1
    _, row_inv = torch.unique(row, return_inverse=True)
    n_row = int(row_inv.max()) + 1

    def ep_weighted(mask):
        f = torch.zeros(n_ep, dtype=torch.float64).index_add_(0, ep_inv, mask.double())
        return float((f / torch.bincount(ep_inv).double()).mean())

    mis = z_r != z_e
    nz = A != 0
    ep_any = torch.zeros(n_ep, dtype=torch.bool).index_put_((ep_inv[mis],), torch.tensor(True))
    rows_per_ep = torch.bincount(torch.unique(torch.stack([ep_inv, row_inv], 1), dim=0)[:, 0], minlength=n_ep)
    first_tok = torch.zeros(n_row, dtype=torch.long).index_put_((row_inv,), torch.arange(len(row_inv)))
    drift = (m_r - m_e)[first_tok].abs()
    nc = float(c_e.norm())
    q = [0.5, 0.9, 0.99, 1.0]
    return {
        "tokens": int(lp.numel()), "episodes": n_ep, "rows": n_row,
        "rows_per_episode": {"mean": float(rows_per_ep.double().mean()), "max": int(rows_per_ep.max())},
        "eps": [eps_low, eps_high],
        "zeroed_token_frac": {"row": float(z_r.double().mean()), "episode": float(z_e.double().mean())},
        "zeroed_episode_weighted": {"row": ep_weighted(z_r), "episode": ep_weighted(z_e)},
        "mismatch_token_frac": float(mis.double().mean()),
        "mismatch_token_frac_A_nonzero": float(mis[nz].double().mean()) if nz.any() else None,
        "episodes_with_mismatch_frac": float(ep_any.double().mean()),
        "D_c": float((c_r - c_e).norm()) / nc if nc > 0 else None,
        "cos_c": float(torch.dot(c_r, c_e) / (c_r.norm() * c_e.norm())) if nc > 0 and float(c_r.norm()) > 0 else None,
        "abs_m_row_minus_m_episode_quantiles": {str(k): float(torch.quantile(drift, k)) for k in q},
        "abs_delta_quantiles": {str(k): float(torch.quantile((lp - old).abs(), k)) for k in q},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--eps-low", type=float, default=GSPO_EPS[0])
    ap.add_argument("--eps-high", type=float, default=GSPO_EPS[1])
    ap.add_argument("--old", choices=["old", "rollout"], default="old")
    ap.add_argument("--e4", action="store_true", help="read E4 per-micro-batch array files")
    ap.add_argument("--json", help="write all results to this file")
    a = ap.parse_args(argv)
    out = {}
    for f in a.files:
        r = audit(*load(f, e4=a.e4, old=a.old), eps_low=a.eps_low, eps_high=a.eps_high)
        out[f] = r
        print(f"{f}: {r['tokens']} tokens, {r['episodes']} episodes, {r['rows']} rows "
              f"(mean {r['rows_per_episode']['mean']:.2f}/episode), eps={r['eps']}")
        print(f"  zeroed (token): row {r['zeroed_token_frac']['row']:.4f}  episode {r['zeroed_token_frac']['episode']:.4f}")
        print(f"  zeroed (episode-weighted): row {r['zeroed_episode_weighted']['row']:.4f}  "
              f"episode {r['zeroed_episode_weighted']['episode']:.4f}")
        print(f"  clip-decision mismatch: {r['mismatch_token_frac']:.4f} of tokens, "
              f"{r['episodes_with_mismatch_frac']:.4f} of episodes")
        print(f"  credit gap D_c = {r['D_c']}, cos = {r['cos_c']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
