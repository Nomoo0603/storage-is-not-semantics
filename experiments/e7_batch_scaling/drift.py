"""E7 drift: one realistic update direction u, and policies theta(lam) = theta_0 + lam * u.

u is one Adam step (torch defaults: betas 0.9/0.999, eps 1e-8) whose state was warmed on 4
minibatches before the step, all from the separate 'drift' pool (never used for evaluation):
  - warm-up: minibatches of 8 complete groups (groups 0-7, 8-15, 16-23, 24-31), episode-unit GSPO
    gradient at theta_0 (on-policy, recompute: delta = 0, no clipping), Adam state updated with lr 0;
  - step: groups 32-39, same gradient, Adam step with lr 1 -> theta_0 + u.
Adam's update is exactly linear in lr given its state, so theta_0 + lam*u is the Adam step at lr
= lam. The drift level is then set by lam alone, along one fixed direction, and theta is
independent of every evaluation pool.

  .venv/bin/python experiments/e7_batch_scaling/drift.py direction
  .venv/bin/python experiments/e7_batch_scaling/drift.py calibrate <pool> <n_groups> lam1 lam2 ...
  .venv/bin/python experiments/e7_batch_scaling/drift.py theta <lam>      -> runs/theta_lam<lam>.pt
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

import e7

U_PATH = e7.RUNS / "drift_direction_u.pt"


def minibatch_grad(model, groups, mode, pool):
    """Episode-unit GSPO gradient of a minibatch of complete groups at theta_0 (old = theta_0)."""
    tot = None
    for es in groups:
        mb = e7.group_mb(es, mode, pool)
        with torch.no_grad():
            cur = e7.R4.all_logp(model, mb, grad=False)
        c, _, _ = e7.R4.credit("episode", cur, cur.clone(), mb)
        (g,) = e7.vjps(model, mb, [c], batched=False)
        tot = g if tot is None else tot.add_(g)
    return tot / len(groups)


def direction():
    torch.set_num_threads(4)
    e7.RUNS.mkdir(parents=True, exist_ok=True)
    groups, mode = e7.load_pool("drift")
    assert len(groups) >= 40, len(groups)
    e7.R4.set_prefix([e for es in groups for e in es])
    model = e7.load_model()
    params = e7.R4.flat_params(model)
    theta0 = torch.cat([p.detach().reshape(-1) for p in params]).clone()
    opt = torch.optim.Adam(params, lr=0.0)
    info = {"warmup_grad_norms": []}
    t0 = time.time()
    for w in range(5):
        g = minibatch_grad(model, groups[8 * w: 8 * w + 8], mode, "drift")
        info["warmup_grad_norms" if w < 4 else "step_grad_norm"] = (
            info["warmup_grad_norms"] + [float(g.norm())] if w < 4 else float(g.norm()))
        off = 0
        for p in params:
            p.grad = g[off: off + p.numel()].view_as(p).clone()
            off += p.numel()
        opt.param_groups[0]["lr"] = 0.0 if w < 4 else 1.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"drift minibatch {w}: |g| {float(g.norm()):.4g} {time.time() - t0:.0f}s", flush=True)
    theta1 = torch.cat([p.detach().reshape(-1) for p in params])
    u = theta1 - theta0
    info.update(u_norm=float(u.norm()), u_absmax=float(u.abs().max()), u_mean_abs=float(u.abs().mean()),
                secs=time.time() - t0)
    torch.save(u, U_PATH)
    (e7.RUNS / "drift_direction.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def set_theta(model, lam):
    u = torch.load(U_PATH)
    off = 0
    with torch.no_grad():
        for p in e7.R4.flat_params(model):
            p.add_(lam * u[off: off + p.numel()].view_as(p))
            off += p.numel()


def calibrate(pool, n_groups, lams):
    """Episode-unit clip fraction (E4 definition: zeroed tokens / all action tokens; also among
    A != 0 tokens) on the first n_groups of `pool`, at each lam. No gradients."""
    torch.set_num_threads(4)
    groups, mode = e7.load_pool(pool)
    groups = groups[:n_groups]
    e7.R4.set_prefix([e for es in groups for e in es])
    model = e7.load_model()
    olds = e7.old_logps(model, groups, mode, pool, e7.DATA / f"old_{pool}_{len(groups)}.pt")
    mbs = [e7.group_mb(es, mode, pool) for es in groups]
    out = []
    base = {k: v.clone() for k, v in model.state_dict().items()}
    for lam in lams:
        model.load_state_dict(base)
        set_theta(model, lam)
        z_all = z_nz = n_all = n_nz = 0
        zt_all = 0
        dstd = []
        for mb, old in zip(mbs, olds):
            with torch.no_grad():
                cur = e7.R4.all_logp(model, mb, grad=False)
            _, z = e7.R4.gspo_unit_loss(cur, old, mb, "episode", e7.R4.EPS_GSPO)
            _, zt = e7.R4.gspo_unit_loss(cur, old, mb, "turn", e7.R4.EPS_GSPO)
            nz = mb.A[mb.ep] != 0
            z_all += int(z.sum()); zt_all += int(zt.sum()); n_all += len(z)
            z_nz += int(z[nz].sum()); n_nz += int(nz.sum())
            dstd.append(float((cur - old).std()))
        r = {"lam": lam, "clip_episode_all": z_all / n_all, "clip_episode_A_nonzero": z_nz / max(n_nz, 1),
             "clip_turn_all": zt_all / n_all, "tok_delta_std_mean": sum(dstd) / len(dstd)}
        out.append(r)
        print(json.dumps(r), flush=True)
    return out


def save_theta(lam):
    model = e7.load_model()
    set_theta(model, lam)
    path = e7.RUNS / f"theta_lam{lam:g}.pt"
    torch.save(model.state_dict(), path)
    print(path)
    return path


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "direction":
        direction()
    elif cmd == "calibrate":
        res = calibrate(sys.argv[2], int(sys.argv[3]), [float(x) for x in sys.argv[4:]])
        tag = os.environ.get("CAL_TAG", "")
        (e7.RUNS / f"calibration_{sys.argv[2]}{tag}.json").write_text(json.dumps(res, indent=1))
    elif cmd == "theta":
        save_theta(float(sys.argv[2]))
