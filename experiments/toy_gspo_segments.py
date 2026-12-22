"""Toy learning experiment: GSPO's sequence-level ratio computed per *episode* (intended) vs
per *segment* (turn) -- the baseline accounting-unit violation (slime, miles).

Everything here is a toy written for this experiment (no framework code): a tabular softmax
policy on a multi-turn copy task.  The two arms share every random draw up to the first update
that differs (paired by seed), so differences are attributable to the ratio unit.

Task: P prompts; an episode has K turns (K ~ Uniform{1..4}, drawn by the environment, not the
policy); each turn emits L tokens from a vocabulary of V; the target token for (prompt, turn,
position) is fixed per seed.  Reward = fraction of correct tokens in the episode (+ N(0, 0.05)
noise).  Group-relative advantages over G samples per prompt (mean-centred, std-normalised).

Loss (GSPO, Zheng et al. 2025): every token t of unit u carries s_u = exp(mean_{t' in u}
(logp - logp_old)); per-token loss -min(s_u A, clip(s_u, 1-eps_l, 1+eps_h) A); token-mean per
episode, mean over episodes.  eps_l=3e-4, eps_h=4e-4 (the paper's values).
Off-policy: each rollout batch is used for M minibatch steps (Adam); the first minibatch is
on-policy (s_u = 1, identical gradients in both arms), later ones are off-policy.

Arms: unit = "episode" (intended) or "segment" (each turn is its own sequence).
Metric: mean reward of the rollout batches (on-policy samples), final = mean of last 10 iters,
plus AUC over all iters and the clip fraction (mechanism check).
"""
import argparse
import json
import math
from pathlib import Path

import torch

P, KMAX, L, V, G = 8, 4, 4, 6, 8


def make_env(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (P, KMAX, L), generator=g)


def rollout(logits, target, gen):
    """Sample G episodes per prompt.  Returns tokens [B,KMAX,L], turn mask [B,KMAX], prompt [B], reward [B]."""
    B = P * G
    prompt = torch.arange(P).repeat_interleave(G)
    K = torch.randint(1, KMAX + 1, (B,), generator=gen)
    turn_mask = (torch.arange(KMAX)[None, :] < K[:, None]).float()
    probs = torch.softmax(logits[prompt], dim=-1)  # [B,KMAX,L,V]
    u = torch.rand(B, KMAX, L, 1, generator=gen)
    tokens = (probs.cumsum(-1) < u).sum(-1).clamp(max=V - 1)
    correct = (tokens == target[prompt]).float() * turn_mask[:, :, None]
    reward = correct.sum((1, 2)) / (turn_mask.sum(1) * L) + 0.05 * torch.randn(B, generator=gen)
    return tokens, turn_mask, prompt, reward


def advantages(reward):
    r = reward.view(P, G)
    a = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
    return a.reshape(-1)


def token_logp(logits, tokens, prompt):
    lp = torch.log_softmax(logits[prompt], dim=-1)
    return lp.gather(-1, tokens[..., None]).squeeze(-1)  # [B,KMAX,L]


def gspo_loss(logp, old, adv, turn_mask, unit, eps_l=3e-4, eps_h=4e-4):
    m = turn_mask[:, :, None].expand_as(logp)
    d = (logp - old) * m
    if unit == "episode":
        mean = d.sum((1, 2)) / m.sum((1, 2))
        s = torch.exp(mean)[:, None, None].expand_as(logp)
    elif unit == "segment":
        mean = d.sum(2) / L  # per turn
        s = torch.exp(mean)[:, :, None].expand_as(logp)
    elif unit == "token":  # EXPLORATORY arm (not pre-registered): PPO-style per-token ratio
        s = torch.exp(d)
    else:
        raise ValueError(unit)
    # GSPO keeps the sequence ratio's gradient path through every token of the unit
    A = adv[:, None, None]
    l1, l2 = -s * A, -s.clamp(1 - eps_l, 1 + eps_h) * A
    tok = torch.maximum(l1, l2) * m
    clipped = ((l2 > l1).float() * m).sum() / m.sum()
    per_ep = tok.sum((1, 2)) / m.sum((1, 2))
    return per_ep.mean(), clipped.item()


def run(seed, unit, iters, minibatches, lr):
    target = make_env(seed)
    torch.manual_seed(seed)
    logits = torch.zeros(P, KMAX, L, V, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=lr)
    gen = torch.Generator().manual_seed(10_000 + seed)
    rewards, clips = [], []
    for it in range(iters):
        with torch.no_grad():
            tokens, turn_mask, prompt, reward = rollout(logits, target, gen)
            adv = advantages(reward)
            old = token_logp(logits, tokens, prompt)
        rewards.append(reward.mean().item())
        perm = torch.randperm(P * G, generator=gen)
        for chunk in perm.chunk(minibatches):
            loss, c = gspo_loss(token_logp(logits, tokens[chunk], prompt[chunk]), old[chunk], adv[chunk],
                                turn_mask[chunk], unit)
            opt.zero_grad()
            loss.backward()
            opt.step()
            clips.append(c)
    return {"rewards": rewards, "clipfrac": sum(clips) / len(clips)}


def ci95(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    from scipy.stats import t as student_t
    t = student_t.ppf(0.975, n - 1)
    return m, m - t * sd / math.sqrt(n), m + t * sd / math.sqrt(n), sd


def bootstrap_ci(xs, B=10_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor(xs)
    idx = torch.randint(0, len(xs), (B, len(xs)), generator=g)
    means = x[idx].mean(1).sort().values
    return means[int(0.025 * B)].item(), means[int(0.975 * B)].item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--out", default=str(Path(__file__).with_suffix(".json")))
    ap.add_argument("--arms", default="episode,segment", help="exploratory: add ',token'")
    a = ap.parse_args()
    arms = a.arms.split(",")
    res = {u: [run(s, u, a.iters, a.minibatches, a.lr) for s in range(a.seeds)] for u in arms}
    final = {u: [sum(r["rewards"][-10:]) / 10 for r in res[u]] for u in res}
    auc = {u: [sum(r["rewards"]) / len(r["rewards"]) for r in res[u]] for u in res}
    clip = {u: [r["clipfrac"] for r in res[u]] for u in res}
    out = {"config": vars(a), "final": final, "auc": auc, "clipfrac": clip,
           "curves": {u: [r["rewards"] for r in res[u]] for u in res}}
    print(f"seeds={a.seeds} iters={a.iters} minibatches/iter={a.minibatches} lr={a.lr}")
    for name, d in (("final reward (last 10 iters)", final), ("AUC (mean reward, all iters)", auc),
                    ("clip fraction", clip)):
        for arm in arms[1:]:
            diff = [s - e for s, e in zip(d[arm], d["episode"])]
            m, lo, hi, sd = ci95(diff)
            blo, bhi = bootstrap_ci(diff)
            me, ms = sum(d["episode"]) / a.seeds, sum(d[arm]) / a.seeds
            dz = m / sd if sd > 0 else float("nan")
            print(f"{name:30s} episode {me:.4f}  {arm} {ms:.4f}  diff({arm}-ep) {m:+.4f} "
                  f"t95 [{lo:+.4f}, {hi:+.4f}] boot95 [{blo:+.4f}, {bhi:+.4f}]  d_z {dz:+.2f}")
            out[f"{name}_diff_{arm}"] = {"mean": m, "t95": [lo, hi], "boot95": [blo, bhi], "d_z": dz}
    Path(a.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
