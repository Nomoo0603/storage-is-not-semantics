"""Trainer-side wiring of the episode-level GSPO ratio in verl's real per-micro-batch loss entry point
(`verl.workers.utils.losses.ppo_loss`, called by the engine workers for every micro-batch).

Patched worktree: ../fw_hist/verl-correction, made by scripts/setup_correction.sh (verl 6e278ed7 + correction/verl-6e278ed7-gspo-episode-ratio.patch).
Opt-in: actor.policy_loss.gspo_ratio_unit = "episode" plus two per-row batch fields, `episode_index` and
`episode_num_rows`. Co-location mode (THEORY.md Prop. 5, option 1): the statistic is computed inside the
micro-batch from the current forward's log-probs, which is exact when all rows of an episode share the
micro-batch. When they do not, ppo_loss raises instead of silently using per-row ratios.

Inputs are built exactly as verl's own CPU test (tests/workers/test_old_logprobs_mismatch_on_cpu.py) builds
them: right-padded prompt/response tensors -> left_right_2_no_padding -> jagged model log-probs.

    .venv/bin/python -m pytest -q correction/test_verl_ppo_loss_integration.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_verl_episode_ratio import EPS_H, EPS_L, HEAVY, PATCHED  # noqa: E402

# flash_attn is not stubbed here: without it verl uses its pure-torch padding port (CPU path).
HEAVY = tuple(h for h in HEAVY if h != "flash_attn")

P = 2  # prompt length


@pytest.fixture(scope="module")
def v():
    if not PATCHED.exists():
        pytest.skip("patched verl worktree not present")
    from unitprobe.loader import import_framework
    import unitprobe.loader as loader
    if loader._FINDER is not None:  # another test module may have stubbed flash_attn process-wide
        loader._FINDER.prefixes.discard("flash_attn")
    for name in [m for m in sys.modules if m == "flash_attn" or m.startswith("flash_attn.")]:
        del sys.modules[name]
    losses = import_framework(PATCHED, "verl.workers.utils.losses", stubs=HEAVY, clear_prefix="verl")
    pad = import_framework(PATCHED, "verl.utils.tensor.padding", stubs=HEAVY)
    tu = import_framework(PATCHED, "verl.utils.tensor.tensordict_utils", stubs=HEAVY)
    cfgm = import_framework(PATCHED, "verl.workers.config", stubs=HEAVY)
    return losses, pad, tu, cfgm


def config(cfgm, unit="row", loss_mode="gspo", agg="token-mean"):
    pl = cfgm.PolicyLossConfig(loss_mode=loss_mode, gspo_ratio_unit=unit)
    return cfgm.ActorConfig(strategy="fsdp", rollout_n=1, ppo_micro_batch_size_per_gpu=1, loss_agg_mode=agg,
                            clip_ratio=0.2, clip_ratio_low=EPS_L, clip_ratio_high=EPS_H, policy_loss=pl)


def micro_batch(v, rows, episode_fields=True, num_rows_override=None, dtype=torch.float64, global_info=False,
                rollout_is=False):
    """rows: list of dicts(old, lp, adv, ep, nrows). Returns (data, model_output, leaves)."""
    from tensordict import TensorDict
    _, pad, tu, _ = v
    B = len(rows)
    R = max(r["old"].numel() for r in rows)
    resp_mask = torch.zeros(B, R, dtype=torch.long)
    old = torch.zeros(B, R, dtype=dtype)
    adv = torch.zeros(B, R, dtype=dtype)
    att = torch.zeros(B, P + R, dtype=torch.long)
    for i, r in enumerate(rows):
        n = r["old"].numel()
        resp_mask[i, :n] = 1
        old[i, :n] = r["old"]
        adv[i, :n] = r["adv"]
        att[i, : P + n] = 1
    fields = {
        "prompts": torch.zeros(B, P, dtype=torch.long),
        "responses": torch.zeros(B, R, dtype=torch.long),
        "input_ids": torch.zeros(B, P + R, dtype=torch.long),
        "attention_mask": att,
        "position_ids": torch.arange(P + R).unsqueeze(0).expand(B, -1).clone(),
        "response_mask": resp_mask,
        "old_log_probs": old,
        "advantages": adv,
    }
    if episode_fields:
        fields["episode_index"] = torch.tensor([r["ep"] for r in rows], dtype=torch.long)
        nr = [r["nrows"] for r in rows] if num_rows_override is None else num_rows_override
        fields["episode_num_rows"] = torch.tensor(nr, dtype=torch.long)
    if rollout_is:
        fields["rollout_is_weights"] = torch.ones(B, R, dtype=dtype)
    data = TensorDict(fields, batch_size=[B])
    if global_info:  # the path verl's trainer uses: global token count from the batch
        tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(resp_mask.sum()), global_batch_size=B)
    else:
        tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=None, global_batch_size=None)
    data = pad.left_right_2_no_padding(data)
    leaves = [r["lp"].to(dtype).clone().requires_grad_(True) for r in rows]
    seqs = []
    for i, r in enumerate(rows):
        n = r["old"].numel()
        row = torch.cat([torch.zeros(P - 1, dtype=dtype), leaves[i], torch.zeros(1, dtype=dtype)])
        assert row.numel() == P + n
        seqs.append(row)
    out = {"log_probs": torch.nested.as_nested_tensor(seqs, layout=torch.jagged)}
    return data, out, leaves


def credits(v, rows, unit, agg="token-mean", **kw):
    losses, _, _, cfgm = v
    data, out, leaves = micro_batch(v, rows, **kw)
    loss, _ = losses.ppo_loss(config(cfgm, unit, agg=agg), out, data)
    grads = torch.autograd.grad(loss, leaves)
    return loss.item(), [g.detach() for g in grads]


def episode_rows(old, lp, adv, ep, cuts):
    b = [0] + list(cuts) + [old.numel()]
    return [dict(old=old[x:y], lp=lp[x:y], adv=adv, ep=ep, nrows=len(b) - 1) for x, y in zip(b, b[1:])]


def counterexample(a=0.99):
    old = torch.tensor([-1.1, -0.7, -1.3, -0.9, -1.2], dtype=torch.float64)
    logr = torch.tensor([math.log(a), -2 * math.log(a), math.log(a), 0.0, 0.0], dtype=torch.float64)
    return old, old + logr


def flat(gs):
    return torch.cat(gs)


def test_split_storage_without_the_option_changes_the_credit(v):
    old, lp = counterexample()
    other = dict(old=torch.tensor([-0.5, -0.6, -0.8], dtype=torch.float64),
                 lp=torch.tensor([-0.5, -0.6, -0.8], dtype=torch.float64) + 2e-3, adv=-0.7, ep=1, nrows=1)
    joined = episode_rows(old, lp, 1.0, 0, []) + [other]
    split = episode_rows(old, lp, 1.0, 0, [2]) + [other]
    _, cj = credits(v, joined, "row")
    _, cs = credits(v, split, "row")
    assert (flat(cs) - flat(cj)).abs().max() > 1e-3


@pytest.mark.parametrize("cuts", [[1], [2], [3], [1, 3], [1, 2, 3, 4]])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_episode_unit_makes_split_storage_equal_to_the_joined_episode(v, cuts, sign):
    old, lp = counterexample()
    other = dict(old=torch.tensor([-0.5, -0.6, -0.8], dtype=torch.float64),
                 lp=torch.tensor([-0.5, -0.6, -0.8], dtype=torch.float64) + 2e-3, adv=-0.7, ep=1, nrows=1)
    joined = episode_rows(old, lp, sign, 0, []) + [other]
    split = episode_rows(old, lp, sign, 0, cuts) + [other]
    Lj, cj = credits(v, joined, "row")
    Ls, cs = credits(v, split, "episode")
    torch.testing.assert_close(flat(cs), flat(cj), rtol=1e-12, atol=1e-15)
    assert Ls == pytest.approx(Lj, rel=1e-12)


def test_rows_of_one_episode_split_across_micro_batches_raise(v):
    old, lp = counterexample()
    split = episode_rows(old, lp, 1.0, 0, [2])
    with pytest.raises(ValueError, match="split across micro-batches"):
        credits(v, split[:1], "episode")


def test_missing_episode_fields_raise(v):
    old, lp = counterexample()
    with pytest.raises(ValueError, match="episode_index"):
        credits(v, episode_rows(old, lp, 1.0, 0, [2]), "episode", episode_fields=False)


def test_default_unit_ignores_episode_fields_bitwise(v):
    old, lp = counterexample()
    split = episode_rows(old, lp, 1.0, 0, [2])
    La, ca = credits(v, split, "row", episode_fields=True)
    Lb, cb = credits(v, split, "row", episode_fields=False)
    assert La.hex() == Lb.hex()
    assert all(torch.equal(x, y) for x, y in zip(ca, cb))


@pytest.mark.parametrize("seed", range(12))
def test_random_episodes_and_partitions(v, seed):
    g = torch.Generator().manual_seed(seed)
    rows_j, rows_s = [], []
    for ep in range(3):
        n = int(torch.randint(2, 9, (1,), generator=g))
        old = -torch.rand(n, generator=g, dtype=torch.float64) * 3 - 0.1
        lp = old + torch.randn(n, generator=g, dtype=torch.float64) * 10 ** float(torch.empty(1).uniform_(-4, -2, generator=g))
        adv = float(torch.randn(1, generator=g, dtype=torch.float64))
        k = int(torch.randint(1, n, (1,), generator=g))
        cuts = sorted(torch.randperm(n - 1, generator=g)[:k].add(1).tolist())
        rows_j += episode_rows(old, lp, adv, ep, [])
        rows_s += episode_rows(old, lp, adv, ep, cuts)
    _, cj = credits(v, rows_j, "row")
    _, cs = credits(v, rows_s, "episode")
    torch.testing.assert_close(flat(cs), flat(cj), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("agg", ["seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"])
def test_episode_unit_refuses_seq_mean_aggregation(v, agg):
    """seq-mean-* weights every stored row as a sequence: the episode ratio alone would not remove the
    storage dependence, so the option must refuse instead of silently doing half the job."""
    old, lp = counterexample()
    with pytest.raises(ValueError, match="token-mean"):
        credits(v, episode_rows(old, lp, 1.0, 0, [2]), "episode", agg=agg)


def test_episode_unit_refuses_rollout_is_weights(v):
    old, lp = counterexample()
    with pytest.raises(ValueError, match="rollout_is_weights"):
        credits(v, episode_rows(old, lp, 1.0, 0, [2]), "episode", rollout_is=True)


@pytest.mark.parametrize("seed", range(8))
def test_float32_with_global_batch_info(v, seed):
    """Production dtype (fp32 log-probs) and the trainer's global token-count normalisation."""
    g = torch.Generator().manual_seed(500 + seed)
    rows_j, rows_s = [], []
    for ep in range(3):
        n = int(torch.randint(2, 9, (1,), generator=g))
        old = (-torch.rand(n, generator=g, dtype=torch.float64) * 3 - 0.1).float()
        lp = (old.double() + torch.randn(n, generator=g, dtype=torch.float64) * 10 ** float(torch.empty(1).uniform_(-4, -2, generator=g))).float()
        adv = float(torch.randn(1, generator=g, dtype=torch.float64))
        m = float((lp.double() - old.double()).mean())
        if min(abs(m - math.log1p(EPS_H)), abs(m - math.log1p(-EPS_L))) < 1e-6:
            pytest.skip("episode statistic within fp32 rounding of a clip boundary")
        k = int(torch.randint(1, n, (1,), generator=g))
        cuts = sorted(torch.randperm(n - 1, generator=g)[:k].add(1).tolist())
        rows_j += episode_rows(old, lp, adv, ep, [])
        rows_s += episode_rows(old, lp, adv, ep, cuts)
    Lj, cj = credits(v, rows_j, "row", dtype=torch.float32, global_info=True)
    Ls, cs = credits(v, rows_s, "episode", dtype=torch.float32, global_info=True)
    assert flat(cs).dtype == torch.float32
    torch.testing.assert_close(flat(cs), flat(cj), rtol=1e-6, atol=1e-9)
    assert Ls == pytest.approx(Lj, rel=1e-6)


def shifted_rows(old, lp, adv, ep, cuts):
    """The no-loss-change route (THEORY.md Remark 4): shift each row's old log-probs by
    (row mean log-ratio - episode mean log-ratio), detached, and keep verl's per-row GSPO."""
    rows = episode_rows(old, lp, adv, ep, cuts)
    m_ep = float((lp - old).mean())
    for r in rows:
        r["old"] = r["old"] + (float((r["lp"] - r["old"]).mean()) - m_ep)
    return rows


@pytest.mark.parametrize("cuts", [[1], [2], [3], [1, 3], [1, 2, 3, 4]])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_old_logprob_shift_with_unchanged_row_unit_matches_joined_episode(v, cuts, sign):
    old, lp = counterexample()
    joined = episode_rows(old, lp, sign, 0, [])
    Lj, cj = credits(v, joined, "row")
    Ls, cs = credits(v, shifted_rows(old, lp, sign, 0, cuts), "row")
    torch.testing.assert_close(flat(cs), flat(cj), rtol=1e-12, atol=1e-15)
