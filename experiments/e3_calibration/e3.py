"""E3: does the episode-vs-segment GSPO gap survive fair, equal-budget calibration?

Same toy as E1 (experiments/toy_gspo_segments.py; tabular multi-turn copy task, P=8 prompts x
G=8 samples, K~U{1..4} turns of L=4 tokens, V=6, Adam, M=4 minibatches per rollout batch).
The per-episode token-mean weighting is identical in every arm (it is the partition-preserving
weight of verl #7580 / Outcome-Mass Alignment), so arms differ only in the importance-ratio
unit, the clip range and the learning rate.

Ratio units ("unit"):
  episode  s = exp(mean log-ratio over the episode's tokens)          (GSPO on the logical episode)
  segment  s = exp(mean log-ratio over the turn's tokens)             (GSPO on stored rows)
  recon    segmented storage; each row computes its tokens' loss with the episode's ratio,
           rebuilt from per-row sufficient statistics (sum of log-ratios, token count) that are
           scatter-added to the episode and detached (GSPO-token form). Must equal `episode`.
  token    s_t = per-token ratio (PPO/GRPO-style)
clip: (eps_l, eps_h) or None (no clipping).

Diagnostics every DIAG_EVERY iterations, on the same minibatch and parameters: gradient of the
arm's loss vs gradient of the episode-unit loss with the arm's clip range (cosine, relative
discrepancy); per-step update norm; k3 KL(old||new) at the time of the loss; fraction of tokens
whose gradient is zeroed by clipping, split by advantage sign.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import torch

P, KMAX, L, V, G = 8, 4, 4, 6, 8
ITERS, MINIBATCHES = 600, 4
DIAG_EVERY = 5


def make_env(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (P, KMAX, L), generator=g)


def rollout(logits, target, gen, noise=0.05):
    B = P * G
    prompt = torch.arange(P).repeat_interleave(G)
    K = torch.randint(1, KMAX + 1, (B,), generator=gen)
    turn_mask = (torch.arange(KMAX)[None, :] < K[:, None]).float()
    probs = torch.softmax(logits[prompt], dim=-1)
    u = torch.rand(B, KMAX, L, 1, generator=gen)
    tokens = (probs.cumsum(-1) < u).sum(-1).clamp(max=V - 1)
    correct = (tokens == target[prompt]).float() * turn_mask[:, :, None]
    reward = correct.sum((1, 2)) / (turn_mask.sum(1) * L) + noise * torch.randn(B, generator=gen)
    return tokens, turn_mask, prompt, reward


def advantages(reward):
    r = reward.view(P, G)
    a = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
    return a.reshape(-1)


def token_logp(logits, tokens, prompt):
    lp = torch.log_softmax(logits[prompt], dim=-1)
    return lp.gather(-1, tokens[..., None]).squeeze(-1)


def unit_ratio(logp, old, m, unit):
    """Return the per-token ratio tensor s (same shape as logp) whose gradient path is the
    unit's. `recon` uses segmented rows + scatter-added sufficient statistics."""
    d = (logp - old) * m
    if unit == "episode":
        mean = d.sum((1, 2)) / m.sum((1, 2))
        return torch.exp(mean)[:, None, None].expand_as(logp)
    if unit == "segment":
        mean = d.sum(2) / L
        return torch.exp(mean)[:, :, None].expand_as(logp)
    if unit == "token":
        return torch.exp(d)
    if unit == "recon":
        # storage: one row per (episode, turn); rows only see their own tokens
        B = logp.shape[0]
        rows_lp = logp.reshape(B * KMAX, L)
        rows_old = old.reshape(B * KMAX, L)
        rows_m = m.reshape(B * KMAX, L)
        owner = torch.arange(B).repeat_interleave(KMAX)
        # sufficient statistics per row, all-reduced (scatter-add) to the owning episode
        stat_sum = torch.zeros(B, dtype=logp.dtype).index_add_(0, owner, ((rows_lp - rows_old) * rows_m).sum(1).detach())
        stat_n = torch.zeros(B, dtype=logp.dtype).index_add_(0, owner, rows_m.sum(1))
        log_s = (stat_sum / stat_n)[owner]  # detached episode log-ratio, broadcast back to rows
        # GSPO-token form: value s_episode, gradient s_episode * dlogpi_t / n_episode via token mean
        row_s = torch.exp(rows_lp - rows_lp.detach() + log_s[:, None])
        # sequence-form gradient: d s / d logpi_t = s / n_episode; token form gives s per token, and
        # the per-episode token mean below divides by n_episode -> identical credit (THEORY.md).
        return row_s.reshape(B, KMAX, L)
    raise ValueError(unit)


def loss_fn(logp, old, adv, turn_mask, unit, clip):
    m = turn_mask[:, :, None].expand_as(logp)
    s = unit_ratio(logp, old, m, unit)
    A = adv[:, None, None]
    l1 = -s * A
    if clip is None:
        tok, zeroed = l1 * m, torch.zeros_like(m)
    else:
        l2 = -s.clamp(1 - clip[0], 1 + clip[1]) * A
        tok = torch.maximum(l1, l2) * m
        zeroed = (l2 > l1).float() * m
    if unit in ("episode", "segment"):
        # sequence form: the unit ratio carries the gradient of every token of the unit; the
        # per-episode token mean gives each token weight 1/n_episode (E1 implementation)
        per_ep = tok.sum((1, 2)) / m.sum((1, 2))
    else:
        per_ep = tok.sum((1, 2)) / m.sum((1, 2))
    stats = {
        "zero_pos": float((zeroed * (A > 0)).sum() / ((m * (A > 0)).sum() + 1e-9)),
        "zero_neg": float((zeroed * (A < 0)).sum() / ((m * (A < 0)).sum() + 1e-9)),
        "zero_all": float(zeroed.sum() / m.sum()),
    }
    return per_ep.mean(), stats


def run(cfg):
    """cfg: dict(seed, unit, lr, clip (list|None), iters, minibatches, diag)."""
    torch.set_num_threads(1)
    seed, unit, lr = cfg["seed"], cfg["unit"], cfg["lr"]
    clip = tuple(cfg["clip"]) if cfg["clip"] is not None else None
    iters, M = cfg.get("iters", ITERS), cfg.get("minibatches", MINIBATCHES)
    target = make_env(seed)
    torch.manual_seed(seed)
    logits = torch.zeros(P, KMAX, L, V, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=lr)
    gen = torch.Generator().manual_seed(10_000 + seed)
    rewards, z_pos, z_neg, z_all, kls, upd, cos_l, rel_l = [], [], [], [], [], [], [], []
    t0 = time.time()
    for it in range(iters):
        with torch.no_grad():
            tokens, turn_mask, prompt, reward = rollout(logits, target, gen, cfg.get("noise", 0.05))
            adv = advantages(reward)
            old = token_logp(logits, tokens, prompt)
        rewards.append(reward.mean().item())
        chunks = []
        for _ in range(cfg.get("epochs", 1)):  # E3b: several epochs over the rollout batch (default 1 = E3)
            chunks += list(torch.randperm(P * G, generator=gen).chunk(M))
        for chunk in chunks:
            lp = token_logp(logits, tokens[chunk], prompt[chunk])
            loss, st = loss_fn(lp, old[chunk], adv[chunk], turn_mask[chunk], unit, clip)
            with torch.no_grad():
                mm = turn_mask[chunk][:, :, None].expand_as(lp)
                lr_ = (lp - old[chunk])
                kls.append(float(((torch.exp(-lr_) - 1 + lr_) * mm).sum() / mm.sum()))  # k3 KL(old||new)
            z_pos.append(st["zero_pos"]); z_neg.append(st["zero_neg"]); z_all.append(st["zero_all"])
            opt.zero_grad()
            if cfg.get("diag", True) and it % DIAG_EVERY == 0:
                (g_arm,) = torch.autograd.grad(loss, logits, retain_graph=True)
                lp2 = token_logp(logits, tokens[chunk], prompt[chunk])
                ref, _ = loss_fn(lp2, old[chunk], adv[chunk], turn_mask[chunk], "episode", clip)
                (g_ref,) = torch.autograd.grad(ref, logits)
                na, nr = g_arm.norm().item(), g_ref.norm().item()
                if na > 0 and nr > 0:
                    cos_l.append(float((g_arm * g_ref).sum() / (na * nr)))
                    rel_l.append(float((g_arm - g_ref).norm() / nr))
                logits.grad = g_arm
            else:
                loss.backward()
            before = logits.detach().clone()
            opt.step()
            upd.append(float((logits.detach() - before).norm()))
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    last = rewards[-50:]
    return {
        **{k: cfg[k] for k in ("seed", "unit", "lr", "clip")},
        "final": mean(rewards[-10:]), "auc": mean(rewards), "rewards": rewards,
        "zero_all": mean(z_all), "zero_pos": mean(z_pos), "zero_neg": mean(z_neg),
        "kl": mean(kls), "kl_max": max(kls), "upd": mean(upd),
        "cos_vs_episode": mean(cos_l), "rel_vs_episode": mean(rel_l),
        "last50_sd": (sum((x - mean(last)) ** 2 for x in last) / (len(last) - 1)) ** 0.5,
        "secs": time.time() - t0,
    }


def run_many(cfgs, out_path, procs=None):
    procs = procs or int(__import__("os").environ.get("E3_PROCS", "4"))  # parallelism only; results unaffected
    out_path = Path(out_path)
    done = []
    if out_path.exists():
        done = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    key = lambda c: (c["seed"], c["unit"], c["lr"], tuple(c["clip"]) if c["clip"] else None,
                     c.get("tag", ""), c.get("minibatches", MINIBATCHES))
    have = {key(d) for d in done}
    todo = [c for c in cfgs if key(c) not in have]
    print(f"{out_path.name}: {len(done)} done, {len(todo)} to run", flush=True)
    with Pool(procs) as pool, out_path.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_run_tagged, todo)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)


def _run_tagged(c):
    r = run(c)
    r["tag"] = c.get("tag", "")
    r["minibatches"] = c.get("minibatches", MINIBATCHES)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        for unit in ("episode", "recon", "segment", "token"):
            r = run({"seed": 999, "unit": unit, "lr": 0.002, "clip": [3e-4, 4e-4], "iters": 30})
            print(unit, round(r["final"], 4), round(r["zero_all"], 4), round(r["cos_vs_episode"], 6),
                  round(r["rel_vs_episode"], 6), round(r["secs"], 1))
