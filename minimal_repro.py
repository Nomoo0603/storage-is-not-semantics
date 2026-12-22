"""Minimal reproducer: GSPO's gradient depends on how one episode is stored.

    python minimal_repro.py        (torch only, CPU, < 1 s)

One episode of three model tokens, advantage A = 1, GSPO clip (1 - 3e-4, 1 + 4e-4), one shared
scalar parameter u with d log pi_t / du = (1, 1, -1). The token log-ratios after some optimizer
steps are (log a, -2 log a, log a). The intended objective is GSPO on the *episode*: one ratio
s = exp(mean log-ratio) = 1, nothing clipped. A trainer that stores the episode as two rows
(step-wise multi-turn, compaction segments, length chunking) computes one ratio per row.

Prints, for three storages of the same tokens:
  on-policy (a = 1):        identical gradients                (THEORY.md Prop. 3)
  off-policy, a = 0.99:     scalar losses within 0.4%, gradients -0.333 / -0.330 / +0.330
  corrected (episode stat): identical gradients again          (THEORY.md Prop. 5)
  corrected (old-logprob shift, loss code unchanged): identical gradients (THEORY.md Remark 4)

The direction d log pi / du = (1, 1, -1) is hand-picked so that the two-row storages give
opposite signs along it. In a full parameter space the generic picture is not a sign flip:
for a tabular softmax policy the two storages' gradients are orthogonal (THEORY.md section 8).
The same behaviour on verl's real compute_policy_loss_gspo: correction/test_verl_episode_ratio.py.
"""
import torch

EPS_LO, EPS_HI = 3e-4, 4e-4
DLOGP_DU = torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64)
STORAGES = {"one row   [t1 t2 t3]": [[0, 1, 2]], "two rows [t1][t2 t3]": [[0], [1, 2]],
            "two rows [t1 t2][t3]": [[0, 1], [2]]}


def shift_old(logp, logp_old, rows):
    """Detached per-row shift of the old log-probs so that every row's mean log-ratio equals the
    episode's: logp_old[r] += mean_r(delta) - mean_episode(delta). The unchanged per-row GSPO
    loss then reproduces the episode ratio and its clip decisions (THEORY.md Remark 4)."""
    d = (logp - logp_old).detach()
    out = logp_old.clone()
    for r in rows:
        out[r] = out[r] + d[r].mean() - d.mean()
    return out


def gspo_loss(logp, logp_old, rows, A=1.0, episode_stat=False):
    """Token-mean GSPO-token loss (verl/slime form) over the episode's stored rows.
    episode_stat=True: every row uses the episode's mean log-ratio (detached sum and count,
    which a trainer can all-reduce across rows, micro-batches and ranks)."""
    n = sum(len(r) for r in rows)
    ep_mean = (logp - logp_old).detach().mean()
    loss = 0.0
    for r in rows:
        x, x_old = logp[r], logp_old[r]
        row_mean = ep_mean if episode_stat else (x - x_old).mean().detach()
        s = torch.exp(x - x.detach() + row_mean)  # value: exp(unit mean); gradient: s * dx
        tok = torch.maximum(-s * A, -s.clamp(1 - EPS_LO, 1 + EPS_HI) * A)
        loss = loss + tok.sum() / n
    return loss


def run(a, episode_stat=False, shift=False):
    u = torch.zeros((), dtype=torch.float64, requires_grad=True)
    log_r = torch.log(torch.tensor([a, a ** -2, a], dtype=torch.float64))
    logp_old = torch.log(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    logp = logp_old + log_r + u * DLOGP_DU
    out = {}
    for name, rows in STORAGES.items():
        old = shift_old(logp, logp_old, rows) if shift else logp_old
        L = gspo_loss(logp, old, rows, episode_stat=episode_stat)
        (g,) = torch.autograd.grad(L, u, retain_graph=True)
        out[name] = (L.item(), g.item())
    return out


if __name__ == "__main__":
    for title, a, fix, sh in (("on-policy, a = 1", 1.0, False, False), ("off-policy, a = 0.99", 0.99, False, False),
                              ("off-policy, a = 0.99, episode statistic", 0.99, True, False),
                              ("off-policy, a = 0.99, old-logprob shift (loss unchanged)", 0.99, False, True)):
        print(title)
        for name, (L, g) in run(a, fix, sh).items():
            print(f"  {name}:  loss {L:+.6f}   dL/du {g:+.6f}")
    r = run(0.99)
    assert abs(r["one row   [t1 t2 t3]"][1] + 1 / 3) < 1e-12
    assert r["two rows [t1 t2][t3]"][1] > 0.3  # opposite sign to the intended gradient
    fixed = run(0.99, True)
    assert len({round(g, 12) for _, g in fixed.values()}) == 1
    shifted = run(0.99, shift=True)
    assert all(abs(g - fixed["one row   [t1 t2 t3]"][1]) < 1e-12 for _, g in shifted.values())
    print("assertions passed")
