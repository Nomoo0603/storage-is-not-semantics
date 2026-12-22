"""E3 pre-declared mechanism analysis (PROTOCOL.md, "Additional analyses").

Train the episode arm. At iterations SNAP, after the first minibatch update of that
iteration's rollout batch, take the per-token log-ratios delta = logp - old on the second
minibatch (the first off-policy minibatch) and compare, per unit type:
  * the observed variance of the unit-mean log-ratio, against the Gaussian/ICC model
    var_n = sigma^2 / n * (1 + (n - 1) rho), where rho is the within-turn intraclass
    correlation of the token log-ratios;
  * the observed gradient-zeroed token fraction under GSPO clipping (A > 0: s > 1 + eps_h;
    A < 0: s < 1 - eps_l), against the fraction that model predicts.
Configs: the E1 setting (lr 0.002, paper clip) and the tuned A* (from selection.json).
Seeds 200-209 (evaluation seeds; this is an analysis of the dynamics, not a selection).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e3  # noqa: E402

SNAP = (1, 100, 300)
SEEDS = range(200, 210)


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def snapshot_stats(delta, mask, adv, clip):
    """delta, mask: [B, KMAX, L]; adv: [B]."""
    L = e3.L
    out = {}
    tm = mask[:, :, 0]  # turn present
    # token-level moments over present tokens
    d = delta[mask.bool()]
    mu, sig2 = d.mean().item(), d.var().item()
    # intraclass correlation within turns (one-way ANOVA estimator, equal group size L)
    turns = delta[tm.bool()]  # [n_turns, L]
    k = turns.shape[0]
    grand = turns.mean()
    msb = L * ((turns.mean(1) - grand) ** 2).sum() / (k - 1)
    msw = ((turns - turns.mean(1, keepdim=True)) ** 2).sum() / (k * (L - 1))
    rho = float((msb - msw) / (msb + (L - 1) * msw))
    out.update(tok_mean=mu, tok_var=sig2, icc_turn=rho, n_turns=k)
    lo, hi = math.log(1 - clip[0]), math.log(1 + clip[1])
    for unit in ("segment", "episode"):
        if unit == "segment":
            means = turns.mean(1)
            n = torch.full_like(means, float(L))
            a = adv[:, None].expand_as(tm)[tm.bool()]
            w = n
        else:
            n = mask.sum((1, 2))
            means = (delta * mask).sum((1, 2)) / n
            a = adv
            w = n
        obs_var = means.var().item()
        pred_var = float(((sig2 / n) * (1 + (n - 1) * rho)).mean())
        zero_obs = ((a > 0) & (means > hi)) | ((a < 0) & (means < lo))
        # Gaussian prediction: unit mean ~ N(mu_sign, var_n) with the token mean of its advantage sign
        pred = []
        for ai, ni in zip(a.tolist(), n.tolist()):
            sd = math.sqrt(max(sig2 / ni * (1 + (ni - 1) * rho), 1e-30))
            if ai > 0:
                pred.append(1 - phi((hi - mu_pos) / sd))
            elif ai < 0:
                pred.append(phi((lo - mu_neg) / sd))
            else:
                pred.append(0.0)
        pred = torch.tensor(pred, dtype=w.dtype)
        out[unit] = dict(obs_var=obs_var, pred_var=pred_var,
                         zero_obs=float((zero_obs.float() * w).sum() / w.sum()),
                         zero_pred=float((pred * w).sum() / w.sum()))
    return out


def run_one(seed, lr, clip):
    global mu_pos, mu_neg
    torch.set_num_threads(1)
    target = e3.make_env(seed)
    torch.manual_seed(seed)
    logits = torch.zeros(e3.P, e3.KMAX, e3.L, e3.V, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=lr)
    gen = torch.Generator().manual_seed(10_000 + seed)
    res = {}
    for it in range(max(SNAP) + 1):
        with torch.no_grad():
            tokens, turn_mask, prompt, reward = e3.rollout(logits, target, gen)
            adv = e3.advantages(reward)
            old = e3.token_logp(logits, tokens, prompt)
        perm = torch.randperm(e3.P * e3.G, generator=gen)
        for j, chunk in enumerate(perm.chunk(e3.MINIBATCHES)):
            lp = e3.token_logp(logits, tokens[chunk], prompt[chunk])
            if it in SNAP and j == 1:
                with torch.no_grad():
                    m = turn_mask[chunk][:, :, None].expand_as(lp)
                    delta = (lp - old[chunk]) * m
                    a = adv[chunk]
                    am = a[:, None, None].expand_as(lp)
                    dp, dn = delta[(m > 0) & (am > 0)], delta[(m > 0) & (am < 0)]
                    mu_pos = dp.mean().item() if dp.numel() else 0.0
                    mu_neg = dn.mean().item() if dn.numel() else 0.0
                    st = snapshot_stats(delta, m, a, clip)
                    st.update(mu_pos=mu_pos, mu_neg=mu_neg)
                    res[it] = st
            loss, _ = e3.loss_fn(lp, old[chunk], adv[chunk], turn_mask[chunk], "episode", clip)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return res


mu_pos = mu_neg = 0.0

if __name__ == "__main__":
    sel = json.loads((HERE / "results" / "selection.json").read_text())["selected"]
    configs = {"E1 (lr 0.002, paper clip)": (0.002, (3e-4, 4e-4)),
               "A* (tuned)": (sel["A*"]["lr"], tuple(sel["A*"]["clip"]))}
    allres = {}
    lines = ["| config | iter | token var | ICC within turn | unit | var obs | var pred | zeroed obs | zeroed pred |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, (lr, clip) in configs.items():
        per = [run_one(s, lr, clip) for s in SEEDS]
        allres[name] = per
        for it in SNAP:
            avg = lambda f: sum(f(p[it]) for p in per) / len(per)
            for unit in ("segment", "episode"):
                lines.append(f"| {name} | {it} | {avg(lambda r: r['tok_var']):.3e} | {avg(lambda r: r['icc_turn']):+.3f} | {unit} | "
                             f"{avg(lambda r: r[unit]['obs_var']):.3e} | {avg(lambda r: r[unit]['pred_var']):.3e} | "
                             f"{avg(lambda r: r[unit]['zero_obs']):.3f} | {avg(lambda r: r[unit]['zero_pred']):.3f} |")
    (HERE / "results" / "mechanism.json").write_text(json.dumps(allres))
    (HERE / "results" / "MECHANISM.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
