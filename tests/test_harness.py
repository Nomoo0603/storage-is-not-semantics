"""Harness self-tests (no framework code needed).

The probe must (1) compute exact per-token credit, (2) pass reference implementations of the
objectives it claims, and (3) fail the known-bad reductions it is meant to catch -- including
the baseline result's theorem: a per-row sequence ratio passes on-policy and fails off-policy.
"""
import math

import pytest
import torch

from unitprobe.adapters.base import Adapter, Mode, chunks, contiguous_shards
from unitprobe.batch import OFF_POLICY, ON_POLICY, credit, make_batch
from unitprobe.relations import REGISTRY
from unitprobe.runner import base_batches, compare, run_cell


def grpo_adv(batch):
    """Std-normalised group advantage per *episode* (rows of one episode share it)."""
    ep_reward = {}
    for r in batch.rows:
        ep_reward.setdefault(r.episode, (r.group, r.reward))
    by_group = {}
    for ep, (g, rew) in ep_reward.items():
        by_group.setdefault(g, []).append((ep, rew))
    adv = {}
    for g, items in by_group.items():
        rs = torch.tensor([x[1] for x in items], dtype=torch.float64)
        sd = rs.std() if len(rs) > 1 else torch.tensor(1.0, dtype=torch.float64)
        for ep, rew in items:
            adv[ep] = 0.0 if sd == 0 else float((rew - rs.mean()) / sd)
    return adv


class ToyAdapter(Adapter):
    """Reference objectives with switchable defects.  Not framework code."""
    name = "toy"
    capabilities = frozenset({"dp", "microbatch"})
    native_multirow = True

    def __init__(self):  # no framework checkout
        self.root, self.commit, self._loaded = None, "toy", True
        self.modes = {m: Mode(m, {}) for m in (
            "token_mean_global", "token_mean_per_microbatch", "gspo_per_episode", "gspo_per_row")}

    def load(self):
        pass

    def loss(self, mode, batch, lps, runtime):
        adv = grpo_adv(batch)
        n_tok = sum(float(r.mask.sum()) for r in batch.rows)
        ep_tok = {}
        for r in batch.rows:
            ep_tok[r.episode] = ep_tok.get(r.episode, 0.0) + float(r.mask.sum())
        dp, mbs = runtime.get("dp_size", 1), runtime.get("micro_batch_size")
        total = 0.0
        for shard in contiguous_shards(len(batch.rows), dp):
            for mb in chunks(shard, mbs):
                if mode.name == "token_mean_global":
                    num = sum((-(lps[i] - batch.rows[i].logp_old).exp() * adv[batch.rows[i].episode]
                               * batch.rows[i].mask).sum() for i in mb)
                    total = total + num / n_tok * dp / dp
                elif mode.name == "token_mean_per_microbatch":  # known-bad: local denominator
                    num = sum((-(lps[i] - batch.rows[i].logp_old).exp() * adv[batch.rows[i].episode]
                               * batch.rows[i].mask).sum() for i in mb)
                    den = sum(float(batch.rows[i].mask.sum()) for i in mb)
                    total = total + num / max(den, 1.0) / (len(chunks(shard, mbs)) * dp)
                else:  # GSPO, unclipped for an exact check; per-episode token-mean weights
                    for i in mb:
                        r = batch.rows[i]
                        d = (lps[i] - r.logp_old) * r.mask
                        if mode.name == "gspo_per_row":
                            s = (d.sum() / r.mask.sum().clamp(min=1)).exp()
                        else:  # every row of the episode sees the episode's mean log-ratio
                            rows = [j for j, q in enumerate(batch.rows) if q.episode == r.episode]
                            s = (sum(((lps[j] - batch.rows[j].logp_old) * batch.rows[j].mask).sum()
                                     for j in rows) / ep_tok[r.episode]).exp()
                        total = total + (-s * adv[r.episode] * r.mask).sum() / ep_tok[r.episode] \
                            / len(adv)
        return total


@pytest.fixture(scope="module")
def toy():
    return ToyAdapter()


def test_credit_matches_hand_derivative():
    b = make_batch(n_groups=1, group_size=2, len_range=(3, 3), seed=0, reward_kind="continuous")
    w = torch.tensor([0.5, -2.0, 3.0], dtype=torch.float64)

    def f(bb, lps):
        return sum((lp * w).sum() for lp in lps)

    c = credit(f, b, ON_POLICY)
    for r in b.rows:
        for t, wt in zip(r.tok.tolist(), w.tolist()):
            expected = sum(wt2 for rr in b.rows for t2, wt2 in zip(rr.tok.tolist(), w.tolist()) if t2 == t)
            assert math.isclose(c[t], expected, rel_tol=1e-12)


def test_compare_semantics():
    assert compare({0: 1.0, 1: 2.0}, {0: 1.0, 1: 2.0}, "equal")["ok"]
    r = compare({0: 1.0, 1: 2.0}, {0: 2.0, 1: 4.0}, "proportional")
    assert r["ok"] and math.isclose(r["k"], 2.0)
    assert not compare({0: 1.0, 1: 2.0}, {0: 2.0, 1: 1.0}, "proportional")["ok"]


@pytest.mark.parametrize("rid", ["R01", "R02", "R12", "R13", "R14"])
def test_reference_token_mean_passes(toy, rid):
    for point in (ON_POLICY, OFF_POLICY):
        assert run_cell(toy, toy.modes["token_mean_global"], REGISTRY[rid], point).status == "pass"


@pytest.mark.parametrize("rid", ["R12", "R14"])
def test_per_microbatch_denominator_is_caught(toy, rid):
    c = run_cell(toy, toy.modes["token_mean_per_microbatch"], REGISTRY[rid], ON_POLICY)
    assert c.status == "fail", c


@pytest.mark.parametrize("rid", ["R15", "R16", "R17", "R18"])
def test_gspo_per_episode_passes_split(toy, rid):
    for point in (ON_POLICY, OFF_POLICY):
        assert run_cell(toy, toy.modes["gspo_per_episode"], REGISTRY[rid], point).status == "pass"


@pytest.mark.parametrize("rid", ["R15", "R17"])
def test_gspo_per_row_is_invisible_on_policy_and_caught_off_policy(toy, rid):
    """The baseline theorem: same gradient on-policy, different gradient off-policy."""
    assert run_cell(toy, toy.modes["gspo_per_row"], REGISTRY[rid], ON_POLICY).status == "pass"
    assert run_cell(toy, toy.modes["gspo_per_row"], REGISTRY[rid], OFF_POLICY).status == "fail"


def test_relations_registered():
    assert len(REGISTRY) >= 15
    for r in REGISTRY.values():
        assert r.objective, r.id
    assert len(base_batches()) == 3
