"""E8: short paired online GSPO training on GPT-2 (CPU), episode vs turn vs corrected ratio units.

  .venv/bin/python experiments/e8_online/e8_online.py <arm> <iterations> <lr> [--tag T]
      arm: episode | turn | recon

Each iteration (common random numbers across arms: the same rollout seeds and secrets):
  1. The current policy (bf16 copy, temperature 0.7, E4's game, 'full' context) samples
     16 complete groups x 8 episodes. Each episode gets an id at rollout time; each turn is
     stored as its own row carrying (episode_index, episode_num_rows).
  2. Old log-probs are recomputed in fp32 at the current parameters.
  3. Two minibatches of 8 complete groups, one epoch, Adam:
       minibatch 0 is on-policy (all units give the same gradient);
       minibatch 1 is off-policy by one Adam step (the regime where the unit matters).
     The update uses the arm's ratio unit. 'recon' is the correction: turn rows, with the
     episode statistic built from the rows by their stored episode ids (scatter-add of
     detached (sum delta, count) = the data-parallel all-reduce on one process).
  4. Counterfactual measurement at minibatch 1, in every arm:
       Delta_t = g_turn - g_episode (same data, same parameters),
       xi_t    = (g_episode(first 4 groups) - g_episode(last 4 groups)) / 2,
     whose covariance equals the minibatch-sampling covariance of g_episode at 8 groups.
     Their running sums give the accumulated systematic-plus-noise discrepancy and the
     accumulated sampling noise along the actual trajectory (THEORY §10.4).
  5. For 'recon', the episode statistic is also computed by verl's patched
     compute_episode_log_ratio from the same rows and must agree (cross-implementation check).

Adam (torch defaults) with gradient-norm clipping at 1.0 (verl's and E4's default) on every
step. Its state is warmed before iteration 0 on E7's 'drift' pool (groups 0-31, lr 0, as in
E7's drift direction), so the first update is not a sign step. Outputs: runs/<tag>/log.jsonl, sums.pt, sketch.f32.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "e7_batch_scaling"))
sys.path.insert(0, str(REPO / "experiments" / "e4_gpt2_replay"))
import game  # noqa: E402
import replay as R4  # noqa: E402
import e7  # noqa: E402

GROUPS = int(os.environ.get("E8_GROUPS", "16"))  # smoke tests only; the protocol uses 16
PER, MB_GROUPS = 8, GROUPS // 2
SEED_BASE = 53
RUNS = HERE / "runs"
_M = _T = None
_VER = -1


# ----------------------------------------------------------------------------- rollouts
def _init():
    global _M, _T
    torch.set_num_threads(1)
    _T, m = game.load()
    _M = m.to(torch.bfloat16)


def _one(args):
    global _VER
    ver, wpath, it, g, i = args
    if ver != _VER:
        sd = torch.load(wpath)
        _M.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()})
        _VER = ver
    seed = SEED_BASE * 100_000_000 + it * 10_000 + g * 100 + i
    secret = 1 + int(torch.randint(0, 10, (1,), generator=torch.Generator().manual_seed(SEED_BASE * 1_000_003 + it * 997 + g)))
    ep = game.rollout(_M, _T, secret, g, "full", torch.Generator().manual_seed(seed))
    return {"iter": it, "group": g, "idx": i, "seed": seed, "secret": secret, "reward": ep.reward,
            "turns": [t_.__dict__ for t_ in ep.turns]}


def collect(pool, it, ver, wpath):
    todo = [(ver, str(wpath), it, g, i) for g in range(GROUPS) for i in range(PER)]
    eps = pool.map(_one, todo, chunksize=1)
    # rollout-time ids: one id per episode, one row per turn
    for k, e in enumerate(eps):
        e["episode_index"] = k
        e["episode_num_rows"] = len(e["turns"])
    return eps


# ----------------------------------------------------------------------------- losses
def credit(arm, cur, old, mb):
    rep = {"episode": "episode", "turn": "turn", "recon": "recon"}[arm]
    c, z, _ = R4.credit(rep, cur, old, mb)
    return c, z


_VERL = None


def _verl():
    """verl's patched core_algos (heavy deps stubbed), as in correction/test_verl_episode_ratio.py."""
    global _VERL
    if _VERL is None:
        sys.path.insert(0, str(REPO))
        from unitprobe.loader import import_framework
        root = Path(os.environ.get("VERL_PATCHED", REPO.parent / "fw_hist" / "verl-correction"))
        heavy = ("ray", "vllm", "sglang", "megatron", "transformer_engine", "flash_attn", "liger_kernel", "peft",
                 "wandb", "swanlab", "mlflow", "deepspeed", "apex", "torchdata", "datasets", "transformers",
                 "accelerate", "qwen_vl_utils", "pylatexenc", "math_verify")
        _VERL = import_framework(root, "verl.trainer.ppo.core_algos", stubs=heavy, clear_prefix="verl")
    return _VERL


def verl_episode_check(cur, old, mb, eps_meta):
    """The episode statistic computed by verl's patched compute_episode_log_ratio from turn rows
    that carry the rollout-time (episode_index, episode_num_rows), vs the statistic computed
    directly from contiguous episodes. Returns the max abs difference over rows."""
    ca = _verl()
    rows = mb.units["turn"]
    rid, rinv = torch.unique(rows, return_inverse=True)
    nrow, L = len(rid), int(torch.bincount(rinv).max())
    lp = torch.zeros(nrow, L, dtype=torch.float32)
    olp = torch.zeros(nrow, L, dtype=torch.float32)
    mask = torch.zeros(nrow, L, dtype=torch.float32)
    pos = torch.zeros(nrow, dtype=torch.long)
    for t in range(len(rinv)):
        r = int(rinv[t])
        lp[r, pos[r]] = cur[t]
        olp[r, pos[r]] = old[t]
        mask[r, pos[r]] = 1.0
        pos[r] += 1
    row_ep = torch.zeros(nrow, dtype=torch.long).index_copy(0, rinv, mb.ep)
    # ids as stored at rollout time (global within the iteration), not recomputed from the minibatch
    ep_ids = torch.tensor([eps_meta[int(j)]["episode_index"] for j in row_ep])
    n_rows = torch.tensor([eps_meta[int(j)]["episode_num_rows"] for j in row_ep])
    uniq, local = torch.unique(ep_ids, return_inverse=True)
    got = ca.compute_episode_log_ratio(lp, olp, mask, local, num_episodes=len(uniq), expected_num_rows=n_rows)
    d = (cur - old).double()
    ref = (torch.zeros(mb.B, dtype=torch.float64).index_add(0, mb.ep, d)
           / torch.zeros(mb.B, dtype=torch.float64).index_add(0, mb.ep, torch.ones_like(d)))[row_ep]
    return float((got.double() - ref).abs().max())


# ----------------------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["episode", "turn", "recon"])
    ap.add_argument("iters", type=int)
    ap.add_argument("lr", type=float)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    tag = a.tag or f"{a.arm}_lr{a.lr:g}"
    out = RUNS / tag
    out.mkdir(parents=True, exist_ok=True)
    model = e7.load_model()
    params = R4.flat_params(model)
    n_par = sum(p.numel() for p in params)
    sk = e7.Sketch(n_par)
    # warm Adam on E7's drift pool (theta_0, on-policy, lr 0), as in E7's drift direction
    dgroups, dmode = e7.load_pool("drift")
    R4.set_prefix([e for es in dgroups for e in es])
    opt = torch.optim.Adam(params, lr=0.0)
    for w in range(4):
        g = None
        for es in dgroups[8 * w: 8 * w + 8]:
            mb = e7.group_mb(es, dmode, "drift")
            with torch.no_grad():
                cur = R4.all_logp(model, mb)
            c, _, _ = R4.credit("episode", cur, cur.clone(), mb)
            (v,) = e7.vjps(model, mb, [c])
            g = v if g is None else g.add_(v)
        g /= 8
        off = 0
        for p in params:
            p.grad = g[off: off + p.numel()].view_as(p).clone()
            off += p.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)  # same clipping as the online steps
        opt.step()
        opt.zero_grad(set_to_none=True)
    g = v = None
    gc.collect()
    opt.param_groups[0]["lr"] = a.lr
    wpath = out / "weights_for_workers.pt"
    S = {"delta": torch.zeros(n_par), "xi": torch.zeros(n_par)}
    log = (out / "log.jsonl").open("w")
    skf = (out / "sketch.f32").open("wb")
    # spawn (not fork: the parent has initialised OpenMP), and a fresh pool per iteration so the
    # rollout workers' memory is released before the gradient pass (14 GB machine).
    ctx = get_context("spawn")
    t0 = time.time()
    if True:
        for it in range(a.iters):
            ti = time.time()
            torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, wpath)
            with ctx.Pool(a.workers, initializer=_init) as pool:
                eps = collect(pool, it, it, wpath)
            tr = time.time() - ti
            groups = [eps[g * PER:(g + 1) * PER] for g in range(GROUPS)]
            R4.set_prefix(eps)
            mbs = [e7.group_mb(es, "full", f"online{it}") for es in groups]
            with torch.no_grad():
                olds = [R4.all_logp(model, mb) for mb in mbs]
            rec = {"iter": it, "arm": a.arm, "reward_mean": float(np.mean([e["reward"] for e in eps])),
                   "turns_mean": float(np.mean([len(e["turns"]) for e in eps])), "rollout_secs": tr,
                   # token ids only (not sampler log-probs): identical across arms while bf16 sampling with
                   # common seeds draws the same tokens; a difference marks where the arms' data diverge
                   "rollout_sha1": hashlib.sha1(json.dumps([[e["secret"], [[t_["context"], t_["response"]] for t_ in e["turns"]]]
                                                            for e in eps]).encode()).hexdigest()}
            for k in range(2):
                sel = range(k * MB_GROUPS, (k + 1) * MB_GROUPS)
                g_arm = v = None
                if k == 1:
                    gh = [None, None]
                    dsum = None
                    zf = {"episode": 0, "turn": 0, "n": 0}
                    vcheck = []
                    rcheck = []
                for j, gi in enumerate(sel):
                    mb = mbs[gi]
                    with torch.no_grad():
                        cur = R4.all_logp(model, mb)
                    old = olds[gi]
                    if k == 0:
                        assert torch.equal(cur, old), "minibatch 0 must be exactly on-policy"
                    c_arm, _ = credit(a.arm, cur, old, mb)
                    zero_adv = bool((mb.A == 0).all())  # every credit is exactly 0: skip the backward pass
                    if k == 0:
                        if zero_adv:
                            continue
                        (v,) = e7.vjps(model, mb, [c_arm])
                        g_arm = v if g_arm is None else g_arm.add_(v)
                        continue
                    c_ep, z_ep = credit("episode", cur, old, mb)
                    c_tu, z_tu = credit("turn", cur, old, mb)
                    if a.arm == "recon":
                        vcheck.append(verl_episode_check(cur, old, mb, groups[gi]))
                        # exact in real arithmetic; fp32 summation order differs (rows, then episodes)
                        rel = float((c_arm.double() - c_ep.double()).norm() / (c_ep.double().norm() + 1e-300))
                        assert rel <= 1e-5, f"correction credit differs from episode credit: {rel}"
                        rcheck.append(rel)
                    # first credit: the arm's own credit for episode and recon (bitwise equal to c_ep,
                    # asserted above for recon), c_ep for the turn arm (whose update is g_ep + Delta).
                    c_first = c_ep if a.arm == "turn" else c_arm
                    zf["episode"] += int(z_ep.sum()); zf["turn"] += int(z_tu.sum()); zf["n"] += len(z_ep)
                    if zero_adv:
                        assert float(c_first.abs().max()) == 0.0 and float(c_tu.abs().max()) == 0.0
                        continue
                    v_ep, v_d = e7.vjps(model, mb, [c_first, c_tu - c_ep])
                    h = 0 if j < MB_GROUPS // 2 else 1
                    gh[h] = v_ep.clone() if gh[h] is None else gh[h].add_(v_ep)
                    dsum = v_d.clone() if dsum is None else dsum.add_(v_d)
                    va = v_ep + v_d if a.arm == "turn" else v_ep.clone()
                    g_arm = va if g_arm is None else g_arm.add_(va)
                zeros = lambda: torch.zeros(n_par)
                g_arm = zeros() if g_arm is None else g_arm
                if k == 1:
                    gh = [zeros() if x is None else x for x in gh]
                    dsum = zeros() if dsum is None else dsum
                g_arm /= MB_GROUPS
                if k == 1:
                    g_ep = (gh[0] + gh[1]) / MB_GROUPS
                    delta = dsum / MB_GROUPS
                    # (mean of half 1 - mean of half 2)/2 has Cov = (Sigma_G/4 + Sigma_G/4)/4 = Sigma_G/8,
                    # the sampling covariance of an 8-group minibatch mean, and mean zero.
                    xi = (gh[0] / (MB_GROUPS // 2) - gh[1] / (MB_GROUPS // 2)) / 2
                    S["delta"].add_(delta)
                    S["xi"].add_(xi)
                    rec.update({
                        "clip_episode": zf["episode"] / zf["n"], "clip_turn": zf["turn"] / zf["n"],
                        # fp64 norms: torch's fp32 .norm() over 124M elements is off by ~1.5% on this CPU
                        "g_ep_norm": float(g_ep.double().norm()), "delta_norm": float(delta.double().norm()),
                        "xi_norm": float(xi.double().norm()),
                        "acc_delta_norm": float(S["delta"].double().norm()), "acc_xi_norm": float(S["xi"].double().norm()),
                        "delta_dot_gep": float(torch.dot(delta.double(), g_ep.double())),
                    })
                    if a.arm == "recon":
                        rec["verl_episode_stat_max_abs_diff"] = max(vcheck)
                        rec["recon_credit_rel_diff_max"] = max(rcheck)
                    skf.write(torch.stack([sk(delta), sk(xi), sk(g_ep)]).numpy().astype(np.float32).tobytes())
                    skf.flush()
                off = 0
                for p in params:
                    p.grad = g_arm[off: off + p.numel()].view_as(p).clone()
                    off += p.numel()
                rec[f"grad_norm_mb{k}"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))  # verl/E4 default
                opt.step()
                opt.zero_grad(set_to_none=True)
                # release parameter-sized temporaries before the next pass / the rollout workers (14 GB box)
                g_arm = v = None
                if k == 1:
                    gh = dsum = delta = xi = g_ep = v_ep = v_d = va = None
                gc.collect()
            rec["param_fingerprint"] = float(sum(float(p.detach().double().sum()) for p in params))
            if it + 1 == 3:  # for the recon-vs-episode comparison after 3 iterations
                torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, out / "state_it3.pt")
            rec["secs"] = time.time() - ti
            log.write(json.dumps(rec) + "\n")
            log.flush()
            torch.save(S, out / "sums.pt")
            print(f"{tag} it {it}: reward {rec['reward_mean']:.3f} clip ep/turn {rec['clip_episode']:.3f}/{rec['clip_turn']:.3f} "
                  f"|D| {rec['delta_norm']:.3g} |xi| {rec['xi_norm']:.3g} acc {rec['acc_delta_norm']:.3g}/{rec['acc_xi_norm']:.3g} "
                  f"{rec['secs']:.0f}s", flush=True)
    torch.save(model.state_dict(), out / "final_state.pt")
    (out / "run.json").write_text(json.dumps({"arm": a.arm, "iters": a.iters, "lr": a.lr, "secs": time.time() - t0,
                                              "groups_per_iter": GROUPS, "minibatch_groups": MB_GROUPS}, indent=1))


if __name__ == "__main__":
    main()
