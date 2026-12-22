"""E7 engine: per-group GSPO gradients for several storage units at a fixed (theta_old, theta).

Why per group. With per-episode token means averaged over episodes (E4's and GSPO's
seq-mean-token-mean aggregation) and GRPO advantages computed inside each group, the gradient
of a batch of n complete groups is exactly the mean of n per-group gradients:
    g_R(B) = (1/n) sum_{g in B} G^R_g,
and the G^R_g are i.i.d. when the groups are i.i.d. and theta does not depend on them.
So every batch-level quantity at every batch size is a quadratic form in per-group vectors.

For each group g and unit R this computes, in the full 124M-parameter space:
    G_g        = gradient with episode-unit ratios (the reference objective),
    Delta^R_g  = G^R_g - G_g, as one vector-Jacobian product of the credit difference.
Kept exactly: running sums S_X = sum_g X_g (fp32), and every per-group inner product
<X_g, Y_g> (fp64 dot products). Kept approximately: a sign-randomised strided CountSketch of each
X_g (K buckets), used only for sub-batch and jackknife analyses; exact quantities check it.

Units: episode (reference), turn (each turn its own ratio), perm (the episode's turn lengths in a
random order: same count and length multiset, boundaries moved), random (same count, uniform
cuts: E4's), fixed16, token (positive control), recon (the correction; its credit must equal the
episode credit bitwise, so Delta^recon = 0 exactly; its floating-point parameter gradient is
checked separately).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e4_gpt2_replay"))
import game  # noqa: E402
import replay as R4  # noqa: E402  (E4's replay: forward, losses, credit; reused unchanged)

DATA = HERE / "data"
RUNS = HERE / "runs"
GROUP = 8
DIFF_UNITS = ["turn", "perm", "random", "fixed16", "token"]
VEC_NAMES = ["G"] + DIFF_UNITS  # G = episode-unit gradient; others are Delta^R
K_SKETCH = 1 << 17


# ----------------------------------------------------------------------------- data
def load_pool(pool):
    eps = [json.loads(l) for l in (DATA / f"{pool}.jsonl").read_text().splitlines()]
    by = {}
    for e in eps:
        by.setdefault(e["group"], []).append(e)
    groups = []
    for g in sorted(by):
        es = sorted(by[g], key=lambda e: e["idx"])
        if len(es) == GROUP:
            groups.append(es)
    modes = {e["mode"] for e in eps}
    assert len(modes) == 1, modes
    return groups, modes.pop()


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def perm_segments(lengths, seed):
    """Segment id per token when the episode's turn lengths are laid out in a random order."""
    n = len(lengths)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist() if n > 1 else [0]
    seg = []
    for s, j in enumerate(order):
        seg += [s] * lengths[j]
    return seg


def group_mb(es, mode, pool):
    """E4's minibatch object for one complete group, plus the length-matched 'perm' unit."""
    adv = R4.advantages(es)
    mb = R4.MB(es, list(range(len(es))), adv, mode)
    seg = []
    for j, e in enumerate(es):
        L = [len(t["response"]) for t in e["turns"]]
        seg += perm_segments(L, _seed(pool, e["group"], e["idx"], "perm"))
    mb.units["perm"] = mb.ep * 1024 + torch.tensor(seg)
    return mb


# ----------------------------------------------------------------------------- sketch
class Sketch:
    """x -> sum over rows of (sign * x).view(rows, K): unbiased for inner products over random signs."""

    def __init__(self, n, k=K_SKETCH, seed=20261218):
        self.n, self.k = n, k
        self.rows = math.ceil(n / k)
        g = torch.Generator().manual_seed(seed)
        self.sign = (torch.randint(0, 2, (self.rows * k,), generator=g, dtype=torch.int8) * 2 - 1).float()

    def __call__(self, x):
        buf = torch.zeros(self.rows * self.k)
        buf[: self.n] = x
        return (buf.mul_(self.sign)).view(self.rows, self.k).sum(0)


# ----------------------------------------------------------------------------- model helpers
def load_model():
    _, model = game.load()
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def group_logp(model, mb, grad=False):
    with torch.set_grad_enabled(grad):
        return R4.all_logp(model, mb, grad=grad)


def vjps(model, mb, credits, batched=False):
    """credits: list of flat credit tensors. Returns list of flat parameter gradients (fp32),
    accumulated in place per parameter (no concatenated copies: memory is the binding limit).
    batched=True uses torch's vmap'd VJP (is_grads_batched); it needs len(credits) extra
    parameter-sized buffers at once."""
    params = R4.flat_params(model)
    sizes = [p.numel() for p in params]
    n_par = sum(sizes)
    out = [torch.zeros(n_par) for _ in credits]
    for m in range(mb.n_mb):
        lp = R4.forward_logp(model, R4.mb_rows(mb, m), grad=True)
        sel = mb.tok_mb == m
        if batched:
            C = torch.stack([c[sel] for c in credits])
            gs = torch.autograd.grad(lp, params, grad_outputs=C, is_grads_batched=True)
            off = 0
            for x, n in zip(gs, sizes):
                for i in range(len(credits)):
                    out[i][off: off + n].add_(x[i].reshape(-1))
                off += n
            del gs
        else:
            for i, c in enumerate(credits):
                gs = torch.autograd.grad(lp, params, grad_outputs=c[sel], retain_graph=i < len(credits) - 1)
                off = 0
                for x, n in zip(gs, sizes):
                    out[i][off: off + n].add_(x.reshape(-1))
                    off += n
                del gs
    return out


def clip_stats(z, mb):
    nz = mb.A[mb.ep] != 0
    return {"all": float(z.float().mean()), "A_nonzero": float(z[nz].float().mean()) if nz.any() else None}


# ----------------------------------------------------------------------------- one run
def old_logps(model0, groups, mode, pool, cache):
    """theta_0 recomputed fp32 log-probs per group (the 'recompute' old policy), cached."""
    if cache.exists():
        return torch.load(cache)
    out = []
    for es in groups:
        mb = group_mb(es, mode, pool)
        with torch.no_grad():
            out.append(R4.all_logp(model0, mb, grad=False))
    torch.save(out, cache)
    return out


def save_atomic(obj, path):
    """torch.save to a temporary file, then rename: a restart never leaves a truncated checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def resume_state(meta_path, sums_path, sk_path, row_bytes):
    """Resume after an interruption. Returns (done group records, sums or None). Rolls back to the
    last sums checkpoint: groups.jsonl lines and sketch rows written after it are dropped, and a
    half-written last line (machine restart) is dropped, so the three files stay aligned."""
    done = []
    if meta_path.exists():
        for l in meta_path.read_text().splitlines():
            try:
                done.append(json.loads(l))
            except json.JSONDecodeError:
                break
    if not sums_path.exists():
        assert not done, "groups.jsonl without sums.pt"
        for f in (meta_path, sk_path):
            if f.exists():
                f.unlink()
        return [], None
    S = torch.load(sums_path)
    assert S["n"] <= len(done), (S["n"], len(done))
    done = done[: S["n"]]
    meta_path.write_text("".join(json.dumps(r) + "\n" for r in done))
    with sk_path.open("r+b" if sk_path.exists() else "wb") as f:
        f.truncate(S["n"] * row_bytes)
    assert sk_path.stat().st_size == S["n"] * row_bytes, "sketch shorter than the checkpoint"
    return done, S


def run(pool, theta_path, tag, n_groups=None, k=K_SKETCH, batched=False, exact_check_groups=2):
    """Per-group pass over `pool` at theta (state dict at theta_path; None = theta_0)."""
    torch.set_num_threads(int(os.environ.get("E7_THREADS", "4")))
    torch.manual_seed(0)
    out_dir = RUNS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    groups, mode = load_pool(pool)
    if n_groups:
        groups = groups[:n_groups]
    R4.set_prefix([e for es in groups for e in es])
    model = load_model()
    # theta_0 recompute log-probs are computed in this process, per group, just before the current
    # log-probs, with the same parameter buffers (theta_0 swapped in and out). fp32 log-probs are
    # bitwise reproducible within a process but differ by up to ~1e-4 nats across processes or
    # thread counts (MKL), so a cache from another process would add numerical drift (found by the
    # theta_0 gate, 2026-12-18; see PROTOCOL.md).
    params = R4.flat_params(model)
    theta0 = [p.detach().clone() for p in params]
    theta1 = [p.detach().clone() for p in params]
    if theta_path:
        model.load_state_dict(torch.load(theta_path))
        theta1 = [p.detach().clone() for p in params]
    n_par = sum(p.numel() for p in params)
    sk = Sketch(n_par, k)
    sums_path, meta_path = out_dir / "sums.pt", out_dir / "groups.jsonl"
    sk_path = out_dir / "sketch.f32"
    done, S = resume_state(meta_path, sums_path, sk_path, len(VEC_NAMES) * k * 4)
    if S is None:
        S = {"n": 0, **{v: torch.zeros(n_par) for v in VEC_NAMES}}
    # warm-up forward (discarded): the first fp32 forward of a process is not always bitwise equal to
    # later ones on the same input (theta_0 gate, 2026-12-18), so group 0's old and current
    # log-probs are computed after it
    with torch.no_grad():
        R4.all_logp(model, group_mb(groups[0], mode, pool), grad=False)
    t0 = time.time()
    with meta_path.open("a") as meta_f, sk_path.open("ab") as sk_f:
        for gi in range(len(done), len(groups)):
            es = groups[gi]
            tg = time.time()
            mb = group_mb(es, mode, pool)
            with torch.no_grad():
                for p, q in zip(params, theta0):
                    p.copy_(q)
                old = R4.all_logp(model, mb, grad=False)
                for p, q in zip(params, theta1):
                    p.copy_(q)
                cur = R4.all_logp(model, mb, grad=False)
            cr, zr = {}, {}
            for rep in ["episode", "recon"] + DIFF_UNITS:
                c, z, _ = R4.credit(rep, cur, old, mb)
                cr[rep], zr[rep] = c.double(), z
            # gate: the correction's credit equals the episode credit (exact in real arithmetic;
            # in fp32 up to summation order: row sums then episode sums vs direct episode sums)
            recon_equal = bool(torch.equal(cr["recon"], cr["episode"]))
            recon_rel = float((cr["recon"] - cr["episode"]).norm() / (cr["episode"].norm() + 1e-300))
            cred = [cr["episode"].float()] + [(cr[u] - cr["episode"]).float() for u in DIFF_UNITS]
            zero_adv = bool((mb.A == 0).all())
            if zero_adv:  # all rewards equal: A = 0, so every credit is exactly 0 and so is every vector
                assert all(float(c.abs().max()) == 0.0 for c in cred)
                vecs = [torch.zeros(n_par) for _ in cred]
            else:
                vecs = vjps(model, mb, cred, batched=batched)
            rec = {"i": gi, "group": es[0]["group"], "rewards": [e["reward"] for e in es],
                   "A": [float(a) for a in mb.A], "n_tok": int(len(mb.ep)), "n_turns": [len(e["turns"]) for e in es],
                   "recon_credit_bitwise_equal": recon_equal, "recon_credit_rel_diff": recon_rel,
                   "credit_norm_ep": float(cr["episode"].norm()),
                   "D_c": {u: float((cr[u] - cr["episode"]).norm() / (cr["episode"].norm() + 1e-300)) for u in DIFF_UNITS},
                   "zeroed": {u: clip_stats(zr[u], mb) for u in ["episode"] + DIFF_UNITS},
                   "mismatch": {u: float((zr[u] != zr["episode"]).float().mean()) for u in DIFF_UNITS},
                   "drift": {"tok_mean": float((cur - old).mean()), "tok_std": float((cur - old).std())}}
            # exact per-group Gram (fp64 dot products)
            gram = np.zeros((len(vecs), len(vecs)))
            for a in range(len(vecs)):
                for b in range(a, len(vecs)):
                    gram[a, b] = gram[b, a] = float(torch.dot(vecs[a].double(), vecs[b].double()))
            rec["gram"] = gram.tolist()
            sks = torch.stack([sk(v) for v in vecs])
            for name, v in zip(VEC_NAMES, vecs):
                S[name].add_(v)
            S["n"] += 1
            rec["zero_advantage_group"] = zero_adv
            if gi < exact_check_groups and not zero_adv:  # fp check: separate VJPs for episode and recon credits
                ge, grc = vjps(model, mb, [cr["episode"].float(), cr["recon"].float()], batched=False)
                rec["recon_param_rel_diff"] = float((ge.double() - grc.double()).norm() / ge.double().norm())
                rec["batched_vs_single_rel_diff"] = float((ge.double() - vecs[0].double()).norm() / ge.double().norm())
                del ge, grc
            rec["secs"] = time.time() - tg
            sk_f.write(sks.numpy().astype(np.float32).tobytes())
            sk_f.flush()
            meta_f.write(json.dumps(rec) + "\n")
            meta_f.flush()
            if (gi + 1) % 8 == 0 or gi + 1 == len(groups):
                save_atomic(S, sums_path)
                print(f"{tag}: {gi + 1}/{len(groups)} groups, {time.time() - t0:.0f}s, last {rec['secs']:.1f}s", flush=True)
            del vecs, sks
    save_atomic(S, sums_path)
    (out_dir / "run.json").write_text(json.dumps({
        "pool": pool, "mode": mode, "theta": str(theta_path), "groups": len(groups), "K": k, "n_params": n_par,
        "vec_names": VEC_NAMES, "units": DIFF_UNITS, "batched_vjp": batched, "secs": time.time() - t0}, indent=1))
    return out_dir


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("tag")
    ap.add_argument("--theta", default=None)
    ap.add_argument("--groups", type=int, default=None)
    ap.add_argument("--batched", action="store_true")
    a = ap.parse_args()
    run(a.pool, a.theta, a.tag, a.groups, batched=a.batched)
