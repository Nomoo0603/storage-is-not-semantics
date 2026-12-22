"""Regression tests for the GSPO episode-ratio correction, run against verl's real code.

The patch (verl-6e278ed7-gspo-episode-ratio.patch) is applied to a worktree of verl at the
pinned commit 6e278ed7:

    scripts/setup_correction.sh     (worktree at ../fw_hist/verl-correction; override with VERL_PATCHED)

Then run:

    .venv/bin/python -m pytest -q correction/test_verl_episode_ratio.py

Every test calls verl's own ``compute_policy_loss_gspo`` with a real ``ActorConfig``.
Credits are dL/dlog_prob from autograd. Partition invariance is checked on credits, which is
sufficient for equal parameter gradients in every model (THEORY.md, Lemma 1).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PATCHED = Path(os.environ.get("VERL_PATCHED", REPO.parent / "fw_hist" / "verl-correction"))
ORIGINAL = Path(os.environ.get("VERL_ORIGINAL", REPO.parent / "fw" / "verl"))
HEAVY = ("ray", "vllm", "sglang", "megatron", "transformer_engine", "flash_attn", "liger_kernel", "peft",
         "wandb", "swanlab", "mlflow", "deepspeed", "apex", "torchdata", "datasets", "transformers",
         "accelerate", "qwen_vl_utils", "pylatexenc", "math_verify")
EPS_L, EPS_H = 3e-4, 4e-4


def _load(root):
    from unitprobe.loader import import_framework
    ca = import_framework(root, "verl.trainer.ppo.core_algos", stubs=HEAVY, clear_prefix="verl")
    cfgm = import_framework(root, "verl.workers.config", stubs=HEAVY)
    kw = dict(strategy="fsdp", rollout_n=4, ppo_mini_batch_size=1, ppo_micro_batch_size_per_gpu=1, use_dynamic_bsz=False,
              loss_agg_mode="token-mean", clip_ratio=0.2, clip_ratio_low=EPS_L, clip_ratio_high=EPS_H,
              entropy_coeff=0.0, use_kl_loss=False)
    cfg = cfgm.FSDPActorConfig(**kw) if hasattr(cfgm, "FSDPActorConfig") else cfgm.ActorConfig(**kw)
    return ca, cfg


@pytest.fixture(scope="module")
def verl():
    if not PATCHED.exists():
        pytest.skip("patched verl worktree not present")
    return _load(PATCHED)


def rows_from_partition(old, lp, adv, cuts):
    """One episode (1-D tensors over n tokens) -> padded [R, T] rows at the given cut points."""
    bounds = [0] + list(cuts) + [old.numel()]
    R, T = len(bounds) - 1, max(b - a for a, b in zip(bounds, bounds[1:]))
    O = torch.zeros(R, T, dtype=old.dtype)
    Lp = torch.zeros(R, T, dtype=old.dtype)
    M = torch.zeros(R, T, dtype=old.dtype)
    A = torch.zeros(R, T, dtype=old.dtype)
    where = []
    for r, (a, b) in enumerate(zip(bounds, bounds[1:])):
        O[r, : b - a] = old[a:b]
        Lp[r, : b - a] = lp[a:b]
        M[r, : b - a] = 1
        A[r, : b - a] = adv
        where.append((r, a, b))
    return O, Lp, M, A, where


def credits(ca, cfg, old, lp, adv, cuts, corrected, agg="token-mean"):
    O, Lp, M, A, where = rows_from_partition(old, lp, adv, cuts)
    leaf = Lp.clone().requires_grad_(True)
    kw = {}
    if corrected:
        kw["episode_log_ratio"] = ca.compute_episode_log_ratio(leaf.detach(), O, M, torch.zeros(len(where), dtype=torch.long))
    loss, metrics = ca.compute_policy_loss_gspo(O, leaf, A, M, loss_agg_mode=agg, config=cfg, **kw)
    (g,) = torch.autograd.grad(loss, leaf)
    c = torch.cat([g[r, : b - a] for r, a, b in where])
    return c, float(loss), metrics["actor/pg_clipfrac"]


def counterexample(a):
    old = torch.zeros(3, dtype=torch.float64)
    lp = torch.log(torch.tensor([a, a ** -2, a], dtype=torch.float64))
    return old, lp


@pytest.mark.parametrize("a", [0.9992, 0.99])
def test_counterexample_uncorrected_partitions_disagree(verl, a):
    """Documents the defect: partitions A={1,2|3} and B={1|2,3} give different credits."""
    ca, cfg = verl
    old, lp = counterexample(a)
    cA, _, _ = credits(ca, cfg, old, lp, 1.0, [2], corrected=False)
    cB, _, _ = credits(ca, cfg, old, lp, 1.0, [1], corrected=False)
    cW, _, _ = credits(ca, cfg, old, lp, 1.0, [], corrected=False)
    assert not torch.allclose(cA, cW) and not torch.allclose(cB, cW)


@pytest.mark.parametrize("a", [0.9992, 0.99])
def test_counterexample_corrected_partitions_equal_whole(verl, a):
    ca, cfg = verl
    old, lp = counterexample(a)
    cW, lW, _ = credits(ca, cfg, old, lp, 1.0, [], corrected=False)
    for cuts in ([2], [1], [1, 2]):
        c, l, _ = credits(ca, cfg, old, lp, 1.0, cuts, corrected=True)
        assert torch.allclose(c, cW, rtol=0, atol=1e-15), (cuts, c, cW)
        assert abs(l - lW) < 1e-15


@pytest.mark.parametrize("seed", range(40))
def test_random_partitions_match_whole_episode(verl, seed):
    """Random episode, random off-policy drift (some rows clipped), random partition, both signs of A."""
    ca, cfg = verl
    g = torch.Generator().manual_seed(seed)
    n = int(torch.randint(4, 60, (1,), generator=g))
    old = -torch.rand(n, generator=g, dtype=torch.float64) * 5
    lp = old + torch.randn(n, generator=g, dtype=torch.float64) * 10 ** float(torch.empty(1).uniform_(-4, -2, generator=g))
    adv = float(torch.randn(1, generator=g))
    k = int(torch.randint(1, min(n, 6), (1,), generator=g))
    cuts = sorted(torch.randperm(n - 1, generator=g)[:k].add(1).tolist())
    cW, lW, _ = credits(ca, cfg, old, lp, adv, [], corrected=False)
    c, l, _ = credits(ca, cfg, old, lp, adv, cuts, corrected=True)
    assert torch.allclose(c, cW, rtol=1e-12, atol=1e-15)
    assert abs(l - lW) <= 1e-12 * max(1.0, abs(lW))


def test_masked_tokens_do_not_enter_the_statistic(verl):
    """A rejected (masked) token with a huge log-ratio must not move the episode ratio (cf. verl #8636)."""
    ca, _ = verl
    O = torch.zeros(2, 4, dtype=torch.float64)
    L = torch.tensor([[1e-4, 2e-4, 0.0, 0.0], [3e-4, 50.0, 0.0, 0.0]], dtype=torch.float64)
    M = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.float64)
    s = ca.compute_episode_log_ratio(L, O, M, torch.tensor([0, 0]))
    assert torch.allclose(s, torch.full((2,), 2e-4, dtype=torch.float64))


def test_two_episodes_do_not_mix(verl):
    ca, _ = verl
    O = torch.zeros(3, 2, dtype=torch.float64)
    L = torch.tensor([[1.0, 1.0], [3.0, 3.0], [5.0, 0.0]], dtype=torch.float64) * 1e-3
    M = torch.tensor([[1, 1], [1, 1], [1, 0]], dtype=torch.float64)
    s = ca.compute_episode_log_ratio(L, O, M, torch.tensor([0, 0, 1]))
    assert torch.allclose(s, torch.tensor([2e-3, 2e-3, 5e-3], dtype=torch.float64))


def _dp_worker(rank, world, path, out):
    torch.distributed.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    sys.path.insert(0, str(REPO))
    ca, _ = _load(PATCHED)
    O = torch.zeros(2, 3, dtype=torch.float64)
    # episode 0: rows on both ranks; episode 1: only on rank 1
    if rank == 0:
        L = torch.tensor([[1, 2, 3], [4, 0, 0]], dtype=torch.float64) * 1e-4
        M = torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.float64)
        idx = torch.tensor([0, 0])
    else:
        L = torch.tensor([[5, 6, 0], [7, 7, 7]], dtype=torch.float64) * 1e-4
        M = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.float64)
        idx = torch.tensor([0, 1])
    s = ca.compute_episode_log_ratio(L, O, M, idx, num_episodes=2, process_group=torch.distributed.group.WORLD)
    Path(out + f".{rank}").write_text(json.dumps(s.tolist()))
    torch.distributed.destroy_process_group()


def test_data_parallel_all_reduce(verl, tmp_path):
    import torch.multiprocessing as mp
    out = str(tmp_path / "dp")
    mp.spawn(_dp_worker, args=(2, str(tmp_path / "store"), out), nprocs=2, join=True)
    r0 = json.loads(Path(out + ".0").read_text())
    r1 = json.loads(Path(out + ".1").read_text())
    ep0 = (1 + 2 + 3 + 4 + 5 + 6) * 1e-4 / 6
    assert r0 == pytest.approx([ep0, ep0], abs=1e-15)
    assert r1 == pytest.approx([ep0, 7e-4], abs=1e-15)


def test_process_group_requires_num_episodes(verl):
    ca, _ = verl
    z = torch.zeros(1, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="num_episodes"):
        ca.compute_episode_log_ratio(z, z, torch.ones(1, 2), torch.tensor([0]), process_group=object())


def test_expected_num_rows_detects_missing_rows(verl):
    ca, _ = verl
    z = torch.zeros(2, 2, dtype=torch.float64)
    m = torch.ones(2, 2)
    idx = torch.tensor([0, 0])
    ca.compute_episode_log_ratio(z, z, m, idx, expected_num_rows=torch.tensor([2, 2]))
    with pytest.raises(ValueError, match="missing"):
        ca.compute_episode_log_ratio(z, z, m, idx, expected_num_rows=torch.tensor([3, 3]))


def _dp_missing_worker(rank, world, path, out):
    torch.distributed.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    sys.path.insert(0, str(REPO))
    ca, _ = _load(PATCHED)
    O = torch.zeros(2, 3, dtype=torch.float64)
    L = torch.ones(2, 3, dtype=torch.float64) * 1e-4
    M = torch.ones(2, 3, dtype=torch.float64)
    # episode 0 has 3 rows in total, but only 2 take part in this collective (one per rank)
    idx = torch.tensor([0, 1]) if rank == 0 else torch.tensor([0, 2])
    exp = torch.tensor([3, 1]) if rank == 0 else torch.tensor([3, 1])
    try:
        ca.compute_episode_log_ratio(L, O, M, idx, num_episodes=3, process_group=torch.distributed.group.WORLD,
                                     expected_num_rows=exp)
        res = "no error"
    except ValueError as e:
        res = "raised: " + str(e)[:80]
    Path(out + f".{rank}").write_text(res)
    torch.distributed.destroy_process_group()


def test_data_parallel_missing_row_raises_on_every_rank_holding_the_episode(verl, tmp_path):
    import torch.multiprocessing as mp
    out = str(tmp_path / "dpm")
    mp.spawn(_dp_missing_worker, args=(2, str(tmp_path / "store"), out), nprocs=2, join=True)
    for r in (0, 1):
        assert Path(out + f".{r}").read_text().startswith("raised"), Path(out + f".{r}").read_text()


def _clip_status(ca, cfg, old, lp, adv, cuts):
    """Per-token 'clip active' flags of verl's GSPO for a given storage (sign of A taken into account)."""
    eps_l, eps_h = cfg.clip_ratio_low, cfg.clip_ratio_high
    bounds = [0] + list(cuts) + [old.numel()]
    flags = []
    for a, b in zip(bounds, bounds[1:]):
        m = float((lp[a:b] - old[a:b]).mean())
        s = math.exp(m)
        active = (adv > 0 and s > 1 + eps_h) or (adv < 0 and s < 1 - eps_l)
        flags += [active] * (b - a)
    return flags


def test_random_partition_seeds_exercise_clip_mismatch(verl):
    """Coverage: the 40 random-partition cases must include many where a row's clip status differs
    from the whole episode's (otherwise test_random_partitions_match_whole_episode would be trivial)."""
    ca, cfg = verl
    mismatch, episode_clipped = 0, 0
    for seed in range(40):
        g = torch.Generator().manual_seed(seed)
        n = int(torch.randint(4, 60, (1,), generator=g))
        old = -torch.rand(n, generator=g, dtype=torch.float64) * 5
        lp = old + torch.randn(n, generator=g, dtype=torch.float64) * 10 ** float(torch.empty(1).uniform_(-4, -2, generator=g))
        adv = float(torch.randn(1, generator=g))
        k = int(torch.randint(1, min(n, 6), (1,), generator=g))
        cuts = sorted(torch.randperm(n - 1, generator=g)[:k].add(1).tolist())
        whole = _clip_status(ca, cfg, old, lp, adv, [])
        split = _clip_status(ca, cfg, old, lp, adv, cuts)
        mismatch += whole != split
        episode_clipped += whole[0]
    print(f"seeds with a row/episode clip mismatch: {mismatch}/40; episode clipped: {episode_clipped}/40")
    assert mismatch >= 10 and episode_clipped >= 3


@pytest.mark.parametrize("seed", range(20))
def test_float32_random_partitions_match_whole_episode(verl, seed):
    """Production dtype: fp32 log-probs. The corrected split storage must match the joined episode up to
    fp32 rounding, except where the episode statistic sits within rounding of a clip boundary."""
    ca, cfg = verl
    g = torch.Generator().manual_seed(1000 + seed)
    n = int(torch.randint(4, 60, (1,), generator=g))
    old = (-torch.rand(n, generator=g, dtype=torch.float64) * 5).float()
    lp = (old.double() + torch.randn(n, generator=g, dtype=torch.float64) * 10 ** float(torch.empty(1).uniform_(-4, -2, generator=g))).float()
    adv = float(torch.randn(1, generator=g))
    k = int(torch.randint(1, min(n, 6), (1,), generator=g))
    cuts = sorted(torch.randperm(n - 1, generator=g)[:k].add(1).tolist())
    m = float((lp.double() - old.double()).mean())
    if min(abs(m - math.log1p(cfg.clip_ratio_high)), abs(m - math.log1p(-cfg.clip_ratio_low))) < 1e-6:
        pytest.skip("episode statistic within fp32 rounding of a clip boundary")
    cW, _, _ = credits(ca, cfg, old, lp, adv, [], corrected=True)
    c, _, _ = credits(ca, cfg, old, lp, adv, cuts, corrected=True)
    assert torch.allclose(c, cW, rtol=1e-6, atol=1e-9)


def test_float32_single_row_statistic_vs_default_row_mean(verl):
    """The statistic is accumulated in float64, the default per-row mean in float32. For single-row
    episodes they agree to fp32 rounding but not always bitwise (reported, not hidden)."""
    ca, _ = verl
    g = torch.Generator().manual_seed(7)
    diffs, bitwise = [], 0
    for _ in range(200):
        n = int(torch.randint(1, 50, (1,), generator=g))
        old = (-torch.rand(1, n, generator=g) * 5).float()
        lp = old + torch.randn(1, n, generator=g).float() * 1e-3
        M = torch.ones(1, n)
        default = ((lp - old) * M).sum(-1) / M.sum(-1)
        ours = ca.compute_episode_log_ratio(lp, old, M, torch.tensor([0]))
        bitwise += bool(torch.equal(default, ours))
        scale = float((lp - old).abs().mean()) + 1e-12
        diffs.append(float((default - ours).abs()) / scale)
    print(f"fp32 single-row: bitwise equal {bitwise}/200, max |diff|/mean|delta| = {max(diffs):.2e}")
    assert max(diffs) < 1e-5


ORIGINAL_SNIPPET = r"""
import json, sys, torch
sys.path.insert(0, %(repo)r)
sys.path.insert(0, %(here)r)
from test_verl_episode_ratio import _load
from pathlib import Path
ca, cfg = _load(Path(%(root)r))
g = torch.Generator().manual_seed(123)
O = -torch.rand(6, 9, generator=g, dtype=torch.float64)
L = (O + torch.randn(6, 9, generator=g, dtype=torch.float64) * 3e-3).requires_grad_(True)
M = (torch.rand(6, 9, generator=g) > 0.2).double()
A = torch.randn(6, 1, generator=g, dtype=torch.float64).expand(6, 9).contiguous()
out = {}
for agg in ("token-mean", "seq-mean-token-mean"):
    loss, met = ca.compute_policy_loss_gspo(O, L, A, M, loss_agg_mode=agg, config=cfg)
    (gr,) = torch.autograd.grad(loss, L)
    out[agg] = [float(loss).hex(), [float(x).hex() for x in gr.flatten()], met["actor/pg_clipfrac"]]
print("JSON" + json.dumps(out))
"""


def _run_snippet(root):
    code = ORIGINAL_SNIPPET % dict(repo=str(REPO), here=str(Path(__file__).parent), root=str(root))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    line = [l for l in p.stdout.splitlines() if l.startswith("JSON")]
    assert line, p.stderr[-2000:]
    return json.loads(line[0][4:])


def test_default_behaviour_is_bitwise_unchanged():
    """With episode_log_ratio=None, the patched function equals the original bit for bit."""
    if not (PATCHED.exists() and ORIGINAL.exists()):
        pytest.skip("worktrees not present")
    assert _run_snippet(PATCHED) == _run_snippet(ORIGINAL)
