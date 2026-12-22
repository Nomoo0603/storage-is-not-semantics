"""Independent reference implementations of declared RL post-training objectives.

Written from the papers and standard definitions, not from any framework's code. They are
the oracle for the differential ("ref") check in difftest.py. Semantics are always
*episode-level*: all rows that share an ``episode`` id are one sequence, in row order, so
the reference is the intended objective whatever the row layout.

A spec is a plain dict:

    adv:      "grpo" (group mean/std) | "dr_grpo" (group mean only) | "rloo"
              | "batch_whiten" (REINFORCE++-style, over all episodes) | "raw"
              | "rpp_returns" (HELD-OUT addition for slime #1372, see benchmark/HELDOUT.md:
                REINFORCE++ per-token returns. Reward r_t = -rpp_kl_coef * KL_t on loss-mask
                tokens only, plus the episode reward on the last loss-mask token. KL_t is the
                rpp_kl estimator (k1|k2|k3) of logp_old vs logp_ref.
                G_t = r_t + rpp_gamma * G_{t+1}. If rpp_whiten: (G - mean) / sqrt(var + 1e-8)
                over all loss-mask tokens of the batch, unbiased var. Advantages are per token.)
    std_unbiased: bool (torch.std default True)     adv_eps: float added to the std
    pg:       "ppo_clip" | "vanilla" (−A·ratio) | "gspo_seq" (GSPO eq. 7, sequence ratio,
              clipped per sequence) | "none"
    clip_low, clip_high: ε for the PPO/GSPO clip     dual_clip: c or None
    agg:      "token_mean" (global over all loss tokens) | "seq_mean_token_mean"
              | "seq_mean_token_sum" | "seq_mean_token_sum_norm" (Dr.GRPO: /constant L)
              | "token_sum"
    norm_len: L for seq_mean_token_sum_norm
    kl:       None | "k1" | "k2" | "k3" (KL-as-loss against logp_ref)   kl_coef: β
    kl_agg:   aggregation of the KL term (default: same as agg)
    scale:    an overall positive constant the framework documents (default 1.0)

Fully-masked episodes contribute nothing and are not counted in any denominator.
"""

from __future__ import annotations

import torch

from .batch import DTYPE, Batch

DEFAULT = dict(
    adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", clip_low=0.2, clip_high=0.2,
    dual_clip=None, agg="token_mean", norm_len=None, kl=None, kl_coef=0.0, kl_agg=None,
    scale=1.0, dppo_high=0.2, dppo_low=0.2, adv_tau=1.0,
)


def _episodes(batch: Batch, lps):
    """ep -> dict(group, reward, lp, old, ref, mask) with rows concatenated in order."""
    eps: dict = {}
    for r, lp in zip(batch.rows, lps):
        e = eps.setdefault(r.episode, dict(group=r.group, reward=r.reward, parts=[]))
        e["parts"].append((r.seg, lp, r.logp_old, r.logp_ref, r.mask))
    for e in eps.values():
        parts = sorted(e.pop("parts"), key=lambda p: p[0])
        e["lp"] = torch.cat([p[1] for p in parts])
        e["old"] = torch.cat([p[2] for p in parts])
        e["ref"] = torch.cat([p[3] for p in parts])
        e["mask"] = torch.cat([p[4] for p in parts])
    return eps


def _rpp_returns(eps: dict, s: dict) -> dict:
    """HELD-OUT addition (slime #1372): REINFORCE++ per-token returns; see the module docstring."""
    beta, gamma, est = s.get("rpp_kl_coef", 0.0), s.get("rpp_gamma", 1.0), s.get("rpp_kl", "k1")
    out = {}
    for k, e in eps.items():
        m = e["mask"]
        d = (e["old"] - e["ref"]).detach()
        kl = {"k1": d, "k2": 0.5 * d * d, "k3": (-d).exp() + d - 1.0}[est]
        r = (-beta * kl * m).clone()
        live = torch.nonzero(m > 0).flatten()
        if len(live):
            r[live[-1]] = r[live[-1]] + float(e["reward"])
        G = torch.zeros_like(r)
        run = torch.zeros((), dtype=r.dtype)
        for t in range(r.numel() - 1, -1, -1):
            run = r[t] + gamma * run
            G[t] = run
        out[k] = G
    if s.get("rpp_whiten", True):
        vals = torch.cat([out[k][eps[k]["mask"] > 0] for k in eps])
        n = vals.numel()
        if n:
            mu = vals.mean()
            var = ((vals - mu) ** 2).sum() / (n - 1 if n >= 2 else 1)
            out = {k: (v - mu) / torch.sqrt(var + 1e-8) for k, v in out.items()}
    return out


def advantages(eps: dict, s: dict) -> dict:
    kind = s["adv"]
    out = {}
    if kind == "rpp_returns":  # HELD-OUT addition (slime #1372)
        return _rpp_returns(eps, s)
    if kind == "raw":
        return {k: float(e["reward"]) for k, e in eps.items()}
    if kind == "batch_whiten":
        rs = torch.tensor([e["reward"] for e in eps.values()], dtype=DTYPE)
        mu = rs.mean()
        sd = rs.std(unbiased=s["std_unbiased"]) if len(rs) > 1 else torch.tensor(0.0, dtype=DTYPE)
        return {k: float((e["reward"] - mu) / (sd + s["adv_eps"])) for k, e in eps.items()}
    groups: dict = {}
    for k, e in eps.items():
        groups.setdefault(e["group"], []).append(k)
    for g, ks in groups.items():
        rs = torch.tensor([eps[k]["reward"] for k in ks], dtype=DTYPE)
        n = len(ks)
        mu = rs.mean()
        for k, r in zip(ks, rs):
            if kind == "dr_grpo":
                out[k] = float(r - mu)
            elif kind == "rloo":
                out[k] = float((r - (rs.sum() - r) / (n - 1))) if n > 1 else 0.0
            elif kind == "grpo":
                sd = rs.std(unbiased=s["std_unbiased"]) if n > 1 else torch.tensor(0.0, dtype=DTYPE)
                out[k] = float((r - mu) / (sd + s["adv_eps"]))
            else:
                raise ValueError(kind)
    return out


def _agg(per_tok: dict, eps: dict, mode: str, s: dict):
    """per_tok: ep -> [T] tensor of per-token loss (already masked-out positions ignored)."""
    live = [k for k in eps if float(eps[k]["mask"].sum()) > 0]
    if not live:
        return torch.zeros((), dtype=DTYPE)
    if mode == "token_mean":
        num = sum((per_tok[k] * eps[k]["mask"]).sum() for k in live)
        return num / sum(float(eps[k]["mask"].sum()) for k in live)
    if mode == "token_sum":
        return sum((per_tok[k] * eps[k]["mask"]).sum() for k in live)
    if mode == "seq_mean_token_mean":
        return sum((per_tok[k] * eps[k]["mask"]).sum() / eps[k]["mask"].sum() for k in live) / len(live)
    if mode == "seq_mean_token_sum":
        return sum((per_tok[k] * eps[k]["mask"]).sum() for k in live) / len(live)
    if mode == "seq_mean_token_sum_norm":
        return sum((per_tok[k] * eps[k]["mask"]).sum() for k in live) / (len(live) * s["norm_len"])
    raise ValueError(mode)


def reference_loss(spec: dict):
    s = dict(DEFAULT, **spec)

    def loss(batch: Batch, lps):
        eps = _episodes(batch, lps)
        A = advantages(eps, s)
        per_tok = {}
        seq_level = {}
        for k, e in eps.items():
            m = e["mask"]
            logr = (e["lp"] - e["old"])
            if s["pg"] == "none":
                per_tok[k] = torch.zeros_like(e["lp"])
            elif s["pg"] == "vanilla":
                per_tok[k] = -A[k] * logr.exp()
            elif s["pg"] == "ppo_clip":
                ratio = logr.exp()
                l1 = -A[k] * ratio
                l2 = -A[k] * ratio.clamp(1 - s["clip_low"], 1 + s["clip_high"])
                l = torch.maximum(l1, l2)
                if s["dual_clip"] is not None and A[k] < 0:
                    l = torch.minimum(l, torch.full_like(l, -A[k] * s["dual_clip"]))
                per_tok[k] = l
            elif s["pg"] == "nll":  # POST HOC (transformers GA bug): SFT cross-entropy, -log pi
                per_tok[k] = -e["lp"]
            elif s["pg"] == "dppo_binary":  # POST HOC (prime-rl #2562): DPPO-Binary TV mask
                pd = e["lp"].exp() - e["old"].exp()
                bad = (pd > s["dppo_high"]) if A[k] > 0 else (pd < -s["dppo_low"])
                keep = (~bad).to(DTYPE).detach()
                per_tok[k] = -keep * s["adv_tau"] * A[k] * logr.exp()
            elif s["pg"] == "gspo_seq":
                n = m.sum().clamp(min=1)
                sr = ((logr * m).sum() / n).exp()
                l1 = -A[k] * sr
                l2 = -A[k] * sr.clamp(1 - s["clip_low"], 1 + s["clip_high"])
                seq_level[k] = torch.maximum(l1, l2)
                per_tok[k] = torch.zeros_like(e["lp"])
            else:
                raise ValueError(s["pg"])
        if s["pg"] == "gspo_seq":
            live = [k for k in eps if float(eps[k]["mask"].sum()) > 0]
            L = sum(seq_level[k] for k in live) / max(len(live), 1)
        else:
            L = _agg(per_tok, eps, s["agg"], s)
        if s["kl"] and s["kl_coef"]:
            kl_tok = {}
            for k, e in eps.items():
                d = e["lp"] - e["ref"]
                if s["kl"] == "k1":
                    kl_tok[k] = d
                elif s["kl"] == "k2":
                    kl_tok[k] = 0.5 * d * d
                elif s["kl"] == "logratio_sq":  # POST HOC (prime-rl #2562): Kimi-K2.5 (log π/π_old)^2
                    kl_tok[k] = (e["lp"] - e["old"]) ** 2
                elif s["kl"] == "k3":
                    kl_tok[k] = (-d).exp() + d - 1.0
                else:
                    raise ValueError(s["kl"])
            L = L + s["kl_coef"] * _agg(kl_tok, eps, s["kl_agg"] or s["agg"], s)
        return L * s["scale"]

    return loss
