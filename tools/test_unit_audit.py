"""Tests for tools/unit_audit.py.

    .venv/bin/python -m pytest -q tools/test_unit_audit.py

The verl cross-check needs the patched verl worktree (correction/README.md) and is skipped
without it. It compares the audit's credits with verl 6e278ed7's own compute_policy_loss_gspo:
- for the row unit, with the default path;
- for the episode unit, with ``episode_log_ratio``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "correction"))
sys.path.insert(0, str(REPO))
import unit_audit as ua  # noqa: E402

EPS = (3e-4, 4e-4)


def counterexample(a=0.99):
    lp = torch.log(torch.tensor([a, a ** -2, a], dtype=torch.float64))
    old = torch.zeros(3, dtype=torch.float64)
    ep = torch.zeros(3, dtype=torch.long)
    A = torch.ones(3, dtype=torch.float64)
    return lp, old, ep, A


def random_batch(seed, n_ep=12, max_rows=4, max_len=9, scale=4e-4, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    lp, old, ep, row, A = [], [], [], [], []
    r = 0
    for e in range(n_ep):
        a = float(torch.randn((), generator=g, dtype=torch.float64))
        if e % 5 == 0:
            a = 0.0
        for _ in range(int(torch.randint(1, max_rows + 1, (), generator=g))):
            L = int(torch.randint(1, max_len + 1, (), generator=g))
            o = -torch.rand(L, generator=g, dtype=torch.float64) * 3
            old.append(o)
            lp.append(o + torch.randn(L, generator=g, dtype=torch.float64) * scale)
            ep += [e] * L
            row += [r] * L
            A += [a] * L
            r += 1
    return (torch.cat(lp).to(dtype), torch.cat(old).to(dtype), torch.tensor(ep), torch.tensor(row),
            torch.tensor(A, dtype=dtype))


def test_counterexample_credits_match_minimal_repro():
    """Row storage [t1][t2 t3] vs episode: credits match minimal_repro.py's analytic case."""
    lp, old, ep, A = counterexample()
    row = torch.tensor([0, 1, 1])
    c_r, z_r, _ = ua.gspo_credit(lp, old, A, row, *EPS)
    c_e, z_e, _ = ua.gspo_credit(lp, old, A, ep, *EPS)
    # episode statistic: mean log-ratio 0 -> s = 1, nothing clipped, c_t = -A s / n = -1/3
    assert torch.allclose(c_e, torch.full((3,), -1 / 3, dtype=torch.float64), rtol=0, atol=1e-15)
    assert not z_e.any()
    # row [t1]: log-ratio log(0.99) -> s < 1 - 3e-4 but A > 0 -> not clipped; row [t2 t3]:
    # mean (-2 log a + log a)/2 = -log(a)/2 > 0 -> s = a^-0.5 = 1.005 > 1 + 4e-4 -> clipped (A > 0)
    assert z_r.tolist() == [False, True, True]
    assert c_r[1] == 0 and c_r[2] == 0
    r = ua.audit(lp, old, ep, row, A, *EPS)
    assert r["mismatch_token_frac"] == pytest.approx(2 / 3)
    assert r["episodes_with_mismatch_frac"] == 1.0


def test_one_row_per_episode_is_identical():
    lp, old, ep, _, A = random_batch(0)
    r = ua.audit(lp, old, ep, ep.clone(), A, *EPS)
    assert r["mismatch_token_frac"] == 0.0 and r["D_c"] == 0.0


def test_on_policy_is_invisible():
    """THEORY.md Prop. 3: at delta = 0 every unit gives s = 1, so storage cannot matter."""
    lp, old, ep, row, A = random_batch(1)
    r = ua.audit(old.clone(), old, ep, row, A, *EPS)
    assert r["mismatch_token_frac"] == 0.0 and r["D_c"] == 0.0


def test_token_permutation_invariance():
    lp, old, ep, row, A = random_batch(2, scale=2e-3)
    p = torch.randperm(lp.numel(), generator=torch.Generator().manual_seed(0))
    r1 = ua.audit(lp, old, ep, row, A, *EPS)
    r2 = ua.audit(lp[p], old[p], ep[p], row[p], A[p], *EPS)
    for k in ("mismatch_token_frac", "episodes_with_mismatch_frac", "zeroed_token_frac"):
        assert r1[k] == pytest.approx(r2[k], abs=1e-15)
    assert r1["D_c"] == pytest.approx(r2["D_c"], rel=1e-12)


def test_row_spanning_two_episodes_is_rejected():
    lp, old, ep, A = counterexample()
    ep = torch.tensor([0, 0, 1])
    with pytest.raises(ValueError):
        ua.audit(lp, old, ep, torch.tensor([0, 1, 1]), A, *EPS)


def test_file_roundtrip_npz_and_per_episode_advantage(tmp_path):
    lp, old, ep, row, A = random_batch(3, scale=1e-3)
    epA = torch.zeros(int(ep.max()) + 1, dtype=torch.float64).index_put_((ep,), A)
    f = tmp_path / "b.npz"
    np.savez(f, log_prob=lp.numpy(), old_log_prob=old.numpy(), episode=ep.numpy(), row=row.numpy(),
             episode_advantage=epA.numpy())
    out = ua.main([str(f), "--json", str(tmp_path / "o.json")])
    assert out[str(f)] == ua.audit(lp, old, ep, row, A, *EPS)
    with pytest.raises(KeyError):
        ua.main([str(f), "--old", "rollout"])


# ---- cross-check against verl's real compute_policy_loss_gspo ----

@pytest.fixture(scope="module")
def verl():
    from test_verl_episode_ratio import PATCHED, _load
    if not PATCHED.exists():
        pytest.skip("patched verl worktree not present")
    return _load(PATCHED)


def padded(lp, old, row, A, ep):
    rid = torch.unique(row)
    R, T = len(rid), int(torch.bincount(torch.unique(row, return_inverse=True)[1]).max())
    O = torch.zeros(R, T, dtype=lp.dtype)
    L = torch.zeros(R, T, dtype=lp.dtype)
    M = torch.zeros(R, T, dtype=lp.dtype)
    AA = torch.zeros(R, T, dtype=lp.dtype)
    where, row_ep = [], []
    for i, r in enumerate(rid.tolist()):
        idx = (row == r).nonzero().flatten()
        n = len(idx)
        O[i, :n], L[i, :n], M[i, :n], AA[i, :n] = old[idx], lp[idx], 1, A[idx]
        where.append((i, idx))
        row_ep.append(int(ep[idx[0]]))
    return O, L, M, AA, where, torch.tensor(row_ep)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("scale", [4e-4, 3e-3])
def test_credits_equal_verl(verl, seed, scale):
    ca, cfg = verl
    lp, old, ep, row, A = random_batch(seed, scale=scale)
    O, L, M, AA, where, row_ep = padded(lp, old, row, A, ep)
    for unit in ("row", "episode"):
        leaf = L.clone().requires_grad_(True)
        kw = {}
        if unit == "episode":
            kw["episode_log_ratio"] = ca.compute_episode_log_ratio(leaf.detach(), O, M, row_ep)
        loss, _ = ca.compute_policy_loss_gspo(O, leaf, AA, M, loss_agg_mode="token-mean", config=cfg, **kw)
        (g,) = torch.autograd.grad(loss, leaf)
        c_verl = torch.zeros_like(lp)
        for i, idx in where:
            c_verl[idx] = g[i, : len(idx)]
        c_ours, _, _ = ua.gspo_credit(lp, old, A, row if unit == "row" else ep, *EPS)
        assert torch.allclose(c_ours, c_verl, rtol=0, atol=1e-12), (unit, float((c_ours - c_verl).abs().max()))


def test_cross_check_exercises_both_regimes(verl):
    """Guard against a vacuous cross-check: the random batches must contain clip mismatches."""
    mis = [ua.audit(*random_batch(s, scale=3e-3), *EPS)["mismatch_token_frac"] for s in range(10)]
    assert sum(m > 0 for m in mis) >= 5, mis
