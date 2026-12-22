"""Exploratory (written after E6's preregistered results were read): out-of-sample check of
THEORY.md §4's drift-heterogeneity model of turn-vs-episode clip mismatch, on E6's real drift.

For each condition (lr, k, old-mode) with drift:
1. Observed: the fraction of A != 0 tokens whose GSPO clip status (eps = 3e-4/4e-4) differs
   between the turn unit and the episode unit. This is recomputed from delta = cur - old and
   checked against the replay's own value (they must agree exactly).
2. Model (THEORY §4): delta exchangeable within an episode, with mean mu (estimated
   separately for A > 0 and A < 0 episodes), variance sigma^2 and within-episode correlation
   rho (one-way ICC). Then (m_turn, m_episode) is bivariate normal with
   Var m_u = s2 (1 + (k-1) rho) / k, Var m_tau = Cov = s2 (1 + (n-1) rho) / n.
   The mismatch probability for each turn of each held-out episode, with its real k and n, is
   computed by Monte Carlo (200k draws, fixed seed).
3. Out of sample: the parameters come from one half of the minibatch's episodes (even or odd
   position) and predict the other half; both directions are reported. As context, a trivial
   predictor is shown too: the other half's observed mismatch fraction.
Writes results/mismatch_model.json and results/mismatch_model.md.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
EPS = (3e-4, 4e-4)
BL, BH = math.log(1 - EPS[0]), math.log(1 + EPS[1])
RNG = np.random.default_rng(0)
Z = RNG.standard_normal((200_000, 2))


def status(m, A):
    return np.where(A > 0, m > BH, np.where(A < 0, m < BL, False))


def unit_means(d, uid):
    u, inv = np.unique(uid, return_inverse=True)
    s = np.bincount(inv, weights=d)
    c = np.bincount(inv)
    return (s / c)[inv]


def observed(d, ep, turn_uid, A_ep, sel_eps):
    A = A_ep[ep]
    keep = np.isin(ep, sel_eps) & (A != 0)
    m_ep, m_tu = unit_means(d, ep), unit_means(d, turn_uid)
    mism = status(m_ep, A) != status(m_tu, A)
    return float(mism[keep].mean()) if keep.any() else None, mism


def fit(d, ep, A_ep, eps_idx):
    keep = np.isin(ep, eps_idx)
    dd, ee = d[keep], ep[keep]
    A = A_ep[ee]
    mu = {sgn: float(dd[np.sign(A) == sgn].mean()) if (np.sign(A) == sgn).any() else 0.0 for sgn in (1, -1)}
    r = dd - np.where(A > 0, mu[1], mu[-1])
    s2 = float(r.var())
    # one-way ANOVA ICC over episodes (unequal group sizes)
    g, inv = np.unique(ee, return_inverse=True)
    ni = np.bincount(inv)
    mi = np.bincount(inv, weights=r) / ni
    N, G = len(r), len(g)
    msb = float((ni * (mi - r.mean()) ** 2).sum() / (G - 1))
    msw = float(((r - mi[inv]) ** 2).sum() / (N - G))
    n0 = (N - (ni ** 2).sum() / N) / (G - 1)
    rho = (msb - msw) / (msb + (n0 - 1) * msw) if msb + (n0 - 1) * msw > 0 else 0.0
    return mu, s2, max(rho, 0.0)


def predict(ep, turn_uid, A_ep, eps_idx, mu, s2, rho):
    num = den = 0.0
    for e in eps_idx:
        A = A_ep[e]
        if A == 0:
            continue
        toks = ep == e
        n = int(toks.sum())
        b = BH if A > 0 else BL
        m = mu[1] if A > 0 else mu[-1]
        vt = s2 * (1 + (n - 1) * rho) / n
        for u in np.unique(turn_uid[toks]):
            k = int((turn_uid == u).sum())
            vu = s2 * (1 + (k - 1) * rho) / k
            c = min(vt / math.sqrt(vu * vt), 1.0) if vu > 0 and vt > 0 else 1.0
            mt = m + math.sqrt(vt) * Z[:, 0]
            mu_ = m + math.sqrt(vu) * (c * Z[:, 0] + math.sqrt(max(1 - c * c, 0.0)) * Z[:, 1])
            above_t, above_u = mt > b, mu_ > b
            num += k * float((above_t != above_u).mean())
        den += n
    return num / den if den else None


def main():
    rows = []
    for f in sorted((RES / "arrays").glob("lr*_k*.pt")):
        a = torch.load(f, weights_only=False)
        lr_tag, k = f.stem.split("_k")[0], int(f.stem.split("_k")[1])
        meas = json.loads((RES / f"measure_{lr_tag}.json").read_text())
        pt = [p for p in meas["points"] if p["k"] == k][0]
        for mode in ("recompute", "rollout"):
            if k == 0 and lr_tag != "lr1e-06":
                continue  # theta_0 is shared by every lr: count k = 0 once
            d = (a["cur"] - a[f"old_{mode}"]).double().numpy()
            if np.abs(d).max() == 0:
                continue
            ep, tu, A_ep = a["ep"].numpy(), a["units"]["turn"].numpy(), a["A"].double().numpy()
            B = len(A_ep)
            all_eps = np.arange(B)
            obs_all, _ = observed(d, ep, tu, A_ep, all_eps)
            ref = pt["per"][mode]["turn"]["clip_mismatch_A_nonzero"]
            row = {"cond": f"{lr_tag} k={k} {mode}", "observed": obs_all, "replay_value": ref,
                   "recompute_matches_replay": abs(obs_all - ref) < 1e-6}
            halves = (all_eps[0::2], all_eps[1::2])
            for i, (tr, te) in enumerate((halves, halves[::-1])):
                mu, s2, rho = fit(d, ep, A_ep, tr)
                row[f"split{i}"] = {"mu_pos": mu[1], "mu_neg": mu[-1], "sigma": math.sqrt(s2), "rho": rho,
                                    "predicted": predict(ep, tu, A_ep, te, mu, s2, rho),
                                    "observed_heldout": observed(d, ep, tu, A_ep, te)[0],
                                    "trivial_other_half": observed(d, ep, tu, A_ep, tr)[0]}
            rows.append(row)
    (RES / "mismatch_model.json").write_text(json.dumps(rows, indent=1))
    L = ["# THEORY §4 mismatch model: out-of-sample check on E6 drift (exploratory)", "",
         "Written after E6's preregistered results were read. See `mismatch_model.py` for the method.", "",
         "| condition | observed (all) | replay value | held-out observed | model prediction | trivial (other half) | σ | ρ | μ(A>0) | μ(A<0) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    f3 = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
    for r in rows:
        for i in (0, 1):
            s = r[f"split{i}"]
            L.append(f"| {r['cond']} (split {i}) | {f3(r['observed'])} | {f3(r['replay_value'])} | {f3(s['observed_heldout'])} | "
                     f"{f3(s['predicted'])} | {f3(s['trivial_other_half'])} | {s['sigma']:.4f} | {s['rho']:.3f} | {s['mu_pos']:.2e} | {s['mu_neg']:.2e} |")
    pairs = [(r[f"split{i}"]["predicted"], r[f"split{i}"]["observed_heldout"], r[f"split{i}"]["trivial_other_half"])
             for r in rows for i in (0, 1) if r[f"split{i}"]["observed_heldout"]]
    mae_m = float(np.mean([abs(p - o) for p, o, _ in pairs]))
    mae_t = float(np.mean([abs(t - o) for _, o, t in pairs]))
    ok = all(r["recompute_matches_replay"] for r in rows)
    L += ["", f"Recomputed mismatch equals the replay's own value in every condition: **{ok}**.",
          f"Mean absolute error over {len(pairs)} held-out halves: model **{mae_m:.3f}**, trivial other-half predictor **{mae_t:.3f}**."]
    (RES / "mismatch_model.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
