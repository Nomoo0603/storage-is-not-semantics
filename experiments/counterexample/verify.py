"""Independent verification of the three-token GSPO partition counterexample.

Claim under test (from an external reviewer): one logical trajectory of three tokens with shared
advantage A = 1 and token ratios r = (a, a^-2, a), a = 0.9992, GSPO upper clip 1 + 4e-4,
token-weighted aggregation. Storage partitions
    whole: [t1 t2 t3]      A: [t1] [t2 t3]      B: [t1 t2] [t3]
give equal scalar loss (-1) and equal clip fraction, but along a shared scalar parameter u with
d logpi / du = (1, 1, -1) the gradients are -1/3, -0.333067, +0.333067.

This script checks that claim five independent ways and then replaces the knife-edge instance
by a family with large numerical margins:
  1. exact arithmetic (mpmath, 50 digits);
  2. a normalised softmax policy whose old/current parameters realise the ratios exactly,
     differentiated by autograd (float64);
  3. central finite differences on that policy, including the step sizes at which they fail;
  4. the same computation in float32 and bfloat16;
  5. the real GSPO code of five frameworks at their pinned commits (unitprobe adapters).
Run: .venv/bin/python experiments/counterexample/verify.py  (CPU, < 1 min)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mpmath as mp
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).with_name("results.json")

mp.mp.dps = 50
EPS_L, EPS_H = mp.mpf("3e-4"), mp.mpf("4e-4")  # GSPO paper values
PARTS = {"whole": [[0, 1, 2]], "A": [[0], [1, 2]], "B": [[0, 1], [2]]}
D = [1, 1, -1]  # d logpi_t / du


# ------------------------------------------------------------------ 1. exact arithmetic
def gspo_exact(logr, parts, A=1, d=D, agg="token"):
    """Exact GSPO loss, clip fraction and d loss/du for one trajectory stored as `parts`.

    Unit u has ratio s_u = exp(mean_{t in u} log r_t). Per-token loss -min(s_u A, clip(s_u) A);
    agg='token': mean over all tokens of the trajectory; agg='seq': mean over units of the
    per-unit token mean (verl seq-mean-token-mean, applied to the stored rows).
    d s_u / du = s_u * mean_{t in u} d_t, and the gradient flows only if the unclipped branch is
    the active one (min picks s_u A)."""
    n = sum(len(p) for p in parts)
    loss = grad = clipped_tokens = mp.mpf(0)
    for p in parts:
        s = mp.e ** (mp.fsum(logr[t] for t in p) / len(p))
        sc = min(max(s, 1 - EPS_L), 1 + EPS_H)
        unclipped = s * A <= sc * A  # min(sA, clip(s)A) == sA
        w = mp.mpf(len(p)) / n if agg == "token" else mp.mpf(1) / len(parts)
        loss += -w * min(s * A, sc * A)
        if unclipped:
            grad += -w * A * s * mp.fsum(d[t] for t in p) / len(p)
        else:
            clipped_tokens += len(p)
    return {"loss": loss, "grad": grad, "clipfrac": clipped_tokens / n,
            "unit_ratios": [mp.e ** (mp.fsum(logr[t] for t in p) / len(p)) for p in parts]}


def exact_section(a: mp.mpf, label: str):
    logr = [mp.log(a), -2 * mp.log(a), mp.log(a)]
    res = {}
    for agg in ("token", "seq"):
        for name, parts in PARTS.items():
            r = gspo_exact(logr, parts, agg=agg)
            res[f"{agg}/{name}"] = {k: (mp.nstr(v, 12) if not isinstance(v, list) else [mp.nstr(x, 12) for x in v])
                                    for k, v in r.items()}
    margin = mp.e ** (-mp.log(a) / 2) - (1 + EPS_H)
    res["two_token_ratio_minus_threshold"] = mp.nstr(margin, 6)
    print(f"\n== 1. exact (mpmath, {mp.mp.dps} digits), {label}: a = {a}")
    print(f"   two-token segment ratio a^-1/2 = {mp.nstr(mp.e ** (-mp.log(a) / 2), 12)}; "
          f"minus threshold 1+eps_h = {mp.nstr(margin, 6)}")
    for k in ("token/whole", "token/A", "token/B", "seq/whole", "seq/A", "seq/B"):
        v = res[k]
        print(f"   {k:12s} loss {v['loss']:>16s}  dL/du {v['grad']:>16s}  clipfrac {v['clipfrac']}")
    return res


# ------------------------------------------------------------------ 2-4. a real normalised policy
def build_policy(a: float, dtype=torch.float64):
    """Three decision contexts, vocabulary 3, logits z[c] = z_old[c] + delta[c] + u * k[c].

    z_old: arbitrary fixed logits. delta raises/lowers only the sampled token's logit so that
    pi(y_c)/pi_old(y_c) = r_c exactly. k is chosen so that d log pi(y_c) / du = D[c] at u = 0.
    All probabilities are valid softmax probabilities of one parameterised model family; old and
    current policies differ only in parameters."""
    r = [a, a ** -2, a]
    z_old = torch.tensor([[0.3, -0.2, 0.1], [0.0, 0.5, -0.4], [0.2, 0.2, -0.1]], dtype=torch.float64)
    y = [0, 1, 2]
    delta = torch.zeros(3, 3, dtype=torch.float64)
    for c in range(3):
        p_old = torch.softmax(z_old[c], 0)[y[c]].item()
        # new prob p = r p_old; raise sampled logit by x: p(x) = e^x p_old / (1 - p_old + e^x p_old)
        p = r[c] * p_old
        x = torch.log(torch.tensor(p * (1 - p_old) / (p_old * (1 - p)), dtype=torch.float64))
        delta[c, y[c]] = x
    k = torch.zeros(3, 3, dtype=torch.float64)
    for c in range(3):
        p = torch.softmax(z_old[c] + delta[c], 0)[y[c]].item()
        k[c, y[c]] = D[c] / (1 - p)  # d log softmax_y / d z_y = 1 - p
    return z_old.to(dtype), delta.to(dtype), k.to(dtype), y


def logps(z, y):
    return torch.stack([torch.log_softmax(z[c], 0)[y[c]] for c in range(3)])


def gspo_torch(logp, logp_old, parts, eps_l=3e-4, eps_h=4e-4, agg="token", sg_form=False):
    """GSPO on stored rows. sg_form=True is GSPO-token (verl style): per-token ratio
    sg[s_u] * pi_t / sg[pi_t], which has the same value and, for a shared advantage, the same
    gradient as the sequence form."""
    n = sum(len(p) for p in parts)
    loss = 0.0
    for p in parts:
        idx = torch.tensor(p)
        lr = (logp[idx] - logp_old[idx])
        if sg_form:
            s_tok = torch.exp(logp[idx] - logp[idx].detach() + lr.mean().detach())
            l = torch.maximum(-s_tok, -s_tok.clamp(1 - eps_l, 1 + eps_h))
            w = (1.0 / n) if agg == "token" else 1.0 / (len(parts) * len(p))
            loss = loss + w * l.sum()
        else:
            s = torch.exp(lr.mean())
            l = torch.maximum(-s, -s.clamp(1 - eps_l, 1 + eps_h))
            w = len(p) / n if agg == "token" else 1.0 / len(parts)
            loss = loss + w * l
    return loss


def policy_section(a: float):
    print(f"\n== 2-4. normalised softmax policy (3 contexts x 3 tokens), a = {a}")
    out = {}
    for dtype in (torch.float64, torch.float32, torch.bfloat16):
        z_old, delta, k, y = build_policy(a, dtype)
        lp_old = logps(z_old, y).detach()
        row = {}
        for name, parts in PARTS.items():
            for sg in (False, True):
                u = torch.zeros((), dtype=dtype, requires_grad=True)
                L = gspo_torch(logps(z_old + delta + u * k, y), lp_old, parts, sg_form=sg)
                (g,) = torch.autograd.grad(L, u)
                row[f"{name}/{'gspo-token' if sg else 'gspo'}"] = (float(L), float(g))
        out[str(dtype)] = row
        rr = (logps(z_old + delta, y) - lp_old).exp().tolist()
        print(f"   {str(dtype):15s} realised ratios {[f'{x:.7f}' for x in rr]}")
        for key, (L, g) in row.items():
            print(f"      {key:18s} loss {L:+.7f}  dL/du {g:+.7f}")
    # finite differences, float64, sequence form
    z_old, delta, k, y = build_policy(a, torch.float64)
    lp_old = logps(z_old, y)
    fd = {}
    print("   central finite differences (float64) vs autograd, dL/du:")
    for name, parts in PARTS.items():
        f = lambda uu: float(gspo_torch(logps(z_old + delta + uu * k, y), lp_old, parts))
        row = {}
        for h in (1e-3, 1e-5, 1e-7, 1e-9):
            row[h] = (f(h) - f(-h)) / (2 * h)
        fd[name] = row
        print(f"      {name:6s} " + "  ".join(f"h={h:.0e}: {v:+.6f}" for h, v in row.items()))
    out["finite_differences"] = {n: {str(h): v for h, v in r.items()} for n, r in fd.items()}
    # full-parameter gradient (all 27 logits, both deltas): autograd vs FD, whole vs A vs B
    full = {}
    for name, parts in PARTS.items():
        th = (z_old + delta).clone().requires_grad_(True)
        L = gspo_torch(logps(th, y), lp_old, parts)
        (g,) = torch.autograd.grad(L, th)
        gf = torch.zeros_like(g)
        h = 1e-9
        for i in range(3):
            for j in range(3):
                e = torch.zeros_like(g)
                e[i, j] = h
                gf[i, j] = (float(gspo_torch(logps(z_old + delta + e, y), lp_old, parts))
                            - float(gspo_torch(logps(z_old + delta - e, y), lp_old, parts))) / (2 * h)
        full[name] = g
        print(f"      full 9-logit gradient {name:6s} autograd-vs-FD max abs err {float((g - gf).abs().max()):.2e}")
    cos = lambda x, z: float((x * z).sum() / (x.norm() * z.norm()))
    rel = lambda x, z: float((x - z).norm() / z.norm())
    print(f"   full-gradient cosine: cos(A, whole) {cos(full['A'], full['whole']):+.4f}  "
          f"cos(B, whole) {cos(full['B'], full['whole']):+.4f}  cos(A, B) {cos(full['A'], full['B']):+.4f}")
    print(f"   relative discrepancy D(A,whole) {rel(full['A'], full['whole']):.4f}  D(B,whole) {rel(full['B'], full['whole']):.4f}")
    out["full_gradient"] = {"cos_A_whole": cos(full['A'], full['whole']), "cos_B_whole": cos(full['B'], full['whole']),
                            "cos_A_B": cos(full['A'], full['B'])}
    return out


# ------------------------------------------------------------------ 5. real framework code
def framework_section(a: float):
    """Run every (framework, mode) in its own process: the adapters install module stubs that
    collide when several frameworks are imported into one interpreter."""
    import subprocess
    targets = [("slime", "gspo"), ("verl", "gspo/token-mean"), ("verl", "gspo/seq-mean-token-mean"),
               ("skyrl", "gspo/token_mean"), ("skyrl", "gspo/sequence_mean"),
               ("trl", "gspo (seq IS, grpo agg)"), ("nemo-rl", "gspo")]
    print(f"\n== 5. real framework GSPO code (pinned commits), a = {a}")
    out = {}
    for fw, mode_name in targets:
        cp = subprocess.run([sys.executable, __file__, "--one", fw, mode_name, repr(a)], capture_output=True,
                            text=True, timeout=900)
        line = [l for l in cp.stdout.splitlines() if l.startswith("JSON ")]
        if not line:
            err = (cp.stderr.strip().splitlines() or ["(no output)"])[-1]
            print(f"   {fw:8s} {mode_name:28s} NOT RUN: {err}")
            out[f"{fw}:{mode_name}"] = {"error": err}
            continue
        row = json.loads(line[-1][5:])
        out[f"{fw}:{mode_name}"] = row
        if "error" in row:
            print(f"   {fw:8s} {mode_name:28s} NOT RUN: {row['error']}")
            continue
        cells = "  ".join(f"{n}: {row[n]['dL/du']:+.6f}" if "dL/du" in row[n] else f"{n}: ERR" for n in PARTS)
        print(f"   {fw:8s} {mode_name:28s} dL/du  {cells}")
        for n in PARTS:
            if "credit" in row[n]:
                print(f"            {n:6s} loss {row[n]['loss']:+.7f}  credit(t1,t2,t3) "
                      + " ".join(f"{x:+.6f}" for x in row[n]['credit']))
            else:
                print(f"            {n:6s} {row[n]['error']}")
    return out


def one_framework(fw: str, mode_name: str, a: float):
    """Feed the same logical trajectory to each framework's GSPO through the unitprobe adapters.

    Group 0 holds the test episode (reward 1) and a companion episode (reward 0, unsplit,
    on-policy) so that group-normalised advantages are defined; the companion's tokens have
    their own ids and do not enter the projection. Credits are per token id; the projection is
    sum_t c_t d_t over the three test tokens."""
    from unitprobe.adapters import get as get_adapter
    from unitprobe.batch import Batch, Row, DTYPE
    from unitprobe.relations import DEFAULT_RUNTIME

    logr = torch.tensor([torch.log(torch.tensor(a, dtype=DTYPE)), -2 * torch.log(torch.tensor(a, dtype=DTYPE)),
                         torch.log(torch.tensor(a, dtype=DTYPE))], dtype=DTYPE)
    old = torch.tensor([-1.1, -0.7, -1.3], dtype=DTYPE)

    def batch(parts):
        rows = []
        for si, p in enumerate(parts):
            t = torch.tensor(p, dtype=torch.int64)
            rows.append(Row(tok=t, mask=torch.ones(len(p), dtype=DTYPE), logp_old=old[t].clone(),
                            logp_ref=old[t].clone(), logp_rollout=old[t].clone(), reward=1.0, episode=0,
                            group=0, seg=si, nseg=len(parts)))
        t = torch.tensor([10, 11, 12], dtype=torch.int64)
        o = torch.tensor([-0.9, -1.0, -1.2], dtype=DTYPE)
        rows.append(Row(tok=t, mask=torch.ones(3, dtype=DTYPE), logp_old=o.clone(), logp_ref=o.clone(),
                        logp_rollout=o.clone(), reward=0.0, episode=1, group=0))
        return Batch(rows=rows)

    out = {}
    for _ in [0]:
        try:
            ad = get_adapter(fw)
            ad.ensure_loaded()
            mode = ad.modes[mode_name]
        except Exception as e:  # noqa: BLE001
            print("JSON " + json.dumps({"error": f"{type(e).__name__}: {e}"}))
            return
        row = {}
        for name, parts in PARTS.items():
            b = batch(parts)
            lps = []
            for r in b.rows:
                delta = torch.zeros(r.T, dtype=DTYPE)
                for i, t in enumerate(r.tok.tolist()):
                    if t < 3:
                        delta[i] = logr[t]
                lps.append((r.logp_old + delta).clone().requires_grad_(True))
            try:
                L = ad.loss(mode, b, lps, dict(DEFAULT_RUNTIME))
                grads = torch.autograd.grad(L, lps, allow_unused=True)
            except Exception as e:  # noqa: BLE001
                row[name] = {"error": f"{type(e).__name__}: {e}"}
                continue
            c = {}
            for r, g in zip(b.rows, grads):
                g = torch.zeros(r.T, dtype=DTYPE) if g is None else g.to(DTYPE)
                for t, v in zip(r.tok.tolist(), g.tolist()):
                    c[t] = c.get(t, 0.0) + v
            proj = sum(c.get(t, 0.0) * D[t] for t in range(3))
            row[name] = {"loss": float(L), "credit": [c.get(t, 0.0) for t in range(3)], "dL/du": proj}
        out = row
    print("JSON " + json.dumps(out))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        one_framework(sys.argv[2], sys.argv[3], float(sys.argv[4]))
        return
    res = {}
    res["exact_reviewer"] = exact_section(mp.mpf("0.9992"), "reviewer's knife-edge instance")
    res["exact_margin"] = exact_section(mp.mpf("0.99"), "large-margin instance")
    res["policy_reviewer"] = policy_section(0.9992)
    res["policy_margin"] = policy_section(0.99)
    res["frameworks_reviewer"] = framework_section(0.9992)
    res["frameworks_margin"] = framework_section(0.99)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
