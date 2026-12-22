"""Metamorphic relations: batch/execution transformations and the objective under which
each one must leave the parameter gradient unchanged.

A relation maps (batch, runtime) -> (batch', runtime').  The check compares the per-token
credit vectors c, c' (see batch.py) under the relation's ``expect``:

  * ``equal``         c' == c                      (exact gradient invariance)
  * ``proportional``  c' == k·c for one k > 0       (same direction; k is reported)

Every relation states ``objective``: the objective that makes it an invariance.  A failed
check is only a *difference*; whether it is a bug depends on whether the framework claims
that objective (findings/ and docs/TRIAGE_NOTES.md record that judgement with evidence).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

import torch

from .batch import DTYPE, Batch, Row

Runtime = dict  # {"dp_size": int, "micro_batch_size": int|None}

DEFAULT_RUNTIME: Runtime = {"dp_size": 1, "micro_batch_size": None}


@dataclass
class Relation:
    id: str
    name: str
    transform: Callable[[Batch, Runtime], tuple[Batch, Runtime]]
    objective: str
    expect: str = "equal"  # equal | proportional
    compare_on: str = "union"  # union | original
    source: Callable[[], Batch] | None = None  # optional custom source batch builder
    notes: str = ""
    tags: tuple = ()


REGISTRY: dict[str, Relation] = {}


def relation(id, name, objective, expect="equal", compare_on="union", notes="", tags=()):
    def deco(fn):
        REGISTRY[id] = Relation(id, name, fn, objective, expect, compare_on, None, notes, tags)
        return fn

    return deco


# ------------------------------------------------------------------ helpers


def _fresh_ids(b: Batch):
    ep = max(r.episode for r in b.rows) + 1
    gr = max(r.group for r in b.rows) + 1
    return ep, gr


def _pad_tensor(n, value=0.0):
    return torch.full((n,), value, dtype=DTYPE)


def _reorder(b: Batch, order) -> Batch:
    nb = b.clone()
    nb.rows = [copy.deepcopy(b.rows[i]) for i in order]
    return nb


# ------------------------------------------------------------------ ordering


@relation(
    "R01", "permute rows",
    objective="any objective that is a symmetric function of the samples",
    tags=("ordering",),
)
def permute_rows(b: Batch, rt: Runtime):
    g = torch.Generator().manual_seed(11)
    return _reorder(b, torch.randperm(len(b.rows), generator=g).tolist()), rt


@relation(
    "R02", "permute groups (rows stay contiguous)",
    objective="any objective that is a symmetric function of the prompt groups",
    tags=("ordering",),
)
def permute_groups(b: Batch, rt: Runtime):
    groups = b.groups()
    g = torch.Generator().manual_seed(12)
    perm = [groups[i] for i in torch.randperm(len(groups), generator=g).tolist()]
    order = [i for gid in perm for i, r in enumerate(b.rows) if r.group == gid]
    return _reorder(b, order), rt


# ------------------------------------------------------------------ padding / masking


@relation(
    "R03", "append a fully-masked group of rows",
    objective="objective defined over real (unmasked) tokens/samples only",
    tags=("padding",),
    notes="padding rows carry rewards with non-zero variance so group statistics are finite",
)
def pad_rows(b: Batch, rt: Runtime):
    nb = b.clone()
    ep, gr = _fresh_ids(b)
    G = b.meta.get("group_size", 4)
    for k in range(G):
        T = 5
        nb.rows.append(
            Row(
                tok=torch.full((T,), -1, dtype=torch.int64),
                mask=_pad_tensor(T, 0.0),
                logp_old=_pad_tensor(T, -1.0),
                logp_ref=_pad_tensor(T, -1.0),
                logp_rollout=_pad_tensor(T, -1.0),
                reward=float(k % 2),
                episode=ep + k,
                group=gr,
            )
        )
    return nb, rt


@relation(
    "R04", "right-pad every row with masked positions (wider tensor)",
    objective="objective independent of padded tensor width",
    tags=("padding",),
)
def pad_width(b: Batch, rt: Runtime):
    nb = b.clone()
    for r in nb.rows:
        n = 7
        r.tok = torch.cat([r.tok, torch.full((n,), -1, dtype=torch.int64)])
        r.mask = torch.cat([r.mask, _pad_tensor(n, 0.0)])
        for f in ("logp_old", "logp_ref", "logp_rollout"):
            setattr(r, f, torch.cat([getattr(r, f), _pad_tensor(n, -1.0)]))
    return nb, rt


@relation(
    "R05", "insert masked tool-output tokens inside rows",
    objective="objective defined over model-generated tokens only (tool tokens are context)",
    tags=("masking", "agentic"),
)
def tool_tokens(b: Batch, rt: Runtime):
    nb = b.clone()
    for r in nb.rows:
        if r.T < 2:
            continue
        k = r.T // 2
        n = 4
        r.tok = torch.cat([r.tok[:k], torch.full((n,), -1, dtype=torch.int64), r.tok[k:]])
        r.mask = torch.cat([r.mask[:k], _pad_tensor(n, 0.0), r.mask[k:]])
        for f in ("logp_old", "logp_ref", "logp_rollout"):
            t = getattr(r, f)
            setattr(r, f, torch.cat([t[:k], _pad_tensor(n, -2.0), t[k:]]))
    return nb, rt


# ------------------------------------------------------------------ duplication / composition


@relation(
    "R06", "duplicate the whole batch (copies form new groups)",
    objective="per-sample-mean objective: duplication leaves the gradient unchanged (k=1); "
    "a sum objective doubles it (k=2). Any other k, or a direction change, is a defect",
    expect="proportional",
    tags=("duplication",),
)
def dup_batch(b: Batch, rt: Runtime):
    nb = b.clone()
    ep, gr = _fresh_ids(b)
    for r in b.rows:
        c = copy.deepcopy(r)
        c.episode += ep
        c.group += gr
        nb.rows.append(c)
    return nb, rt


@relation(
    "R07", "duplicate every rollout inside its group (group size G -> 2G)",
    objective="group baseline/scale defined by population statistics of the group's outcome "
    "distribution; Bessel-corrected std changes the scale only",
    expect="proportional",
    tags=("duplication", "group-stats"),
)
def dup_within_group(b: Batch, rt: Runtime):
    nb = b.clone()
    ep, _ = _fresh_ids(b)
    out = []
    for gid in b.groups():
        rows = [r for r in b.rows if r.group == gid]
        out += [copy.deepcopy(r) for r in rows]
        for r in rows:
            c = copy.deepcopy(r)
            c.episode += ep
            out.append(c)
    nb.rows = out
    nb.meta = dict(b.meta, group_size=2 * b.meta.get("group_size", 4))
    return nb, rt


@relation(
    "R08", "add a zero-advantage group (all rewards equal)",
    objective="zero-advantage samples carry no policy-gradient signal; under a mean objective "
    "they may only rescale (dilute) the gradient",
    expect="proportional",
    tags=("filtering",),
)
def zero_adv_group(b: Batch, rt: Runtime):
    nb = b.clone()
    ep, gr = _fresh_ids(b)
    tok0 = b.meta.get("next_tok", 10_000) + 50_000
    G = b.meta.get("group_size", 4)
    for k in range(G):
        T = 6
        lo = -torch.linspace(0.3, 2.0, T, dtype=DTYPE)
        nb.rows.append(
            Row(
                tok=torch.arange(tok0 + k * T, tok0 + (k + 1) * T, dtype=torch.int64),
                mask=_pad_tensor(T, 1.0),
                logp_old=lo,
                logp_ref=lo + 0.05,
                logp_rollout=lo.clone(),
                reward=1.0,
                episode=ep + k,
                group=gr,
            )
        )
    return nb, rt


# ------------------------------------------------------------------ rewards


@relation(
    "R09", "affine reward transform r -> 2.5 r - 0.7",
    objective="std-normalised group advantage (GRPO): invariant to r -> a r + b, a > 0 "
    "(exact up to the eps in the denominator)",
    tags=("reward",),
)
def reward_affine(b: Batch, rt: Runtime):
    nb = b.clone()
    for r in nb.rows:
        r.reward = 2.5 * r.reward - 0.7
    return nb, rt


@relation(
    "R10", "reward shift r -> r + 3",
    objective="any baseline-subtracting estimator (group mean, leave-one-out, batch mean)",
    tags=("reward",),
)
def reward_shift(b: Batch, rt: Runtime):
    nb = b.clone()
    for r in nb.rows:
        r.reward = r.reward + 3.0
    return nb, rt


@relation(
    "R11", "reward scale r -> 4 r",
    objective="same direction for any linear estimator (k = 4 without std normalisation, "
    "k = 1 with it)",
    expect="proportional",
    tags=("reward",),
)
def reward_scale(b: Batch, rt: Runtime):
    nb = b.clone()
    for r in nb.rows:
        r.reward = 4.0 * r.reward
    return nb, rt


# ------------------------------------------------------------------ execution layout


@relation(
    "R12", "gradient accumulation: micro_batch_size = 1",
    objective="micro-batching is an implementation detail: accumulated gradient equals the "
    "full-batch gradient of the stated objective",
    tags=("layout",),
)
def microbatch1(b: Batch, rt: Runtime):
    return b.clone(), dict(rt, micro_batch_size=1)


@relation(
    "R13", "data-parallel sharding: dp_size = 2",
    objective="data parallelism is an implementation detail (all-reduced gradient equals "
    "the single-rank gradient)",
    tags=("layout",),
)
def dp2(b: Batch, rt: Runtime):
    return b.clone(), dict(rt, dp_size=2)


@relation(
    "R14", "dp_size = 2 and micro_batch_size = 1 together",
    objective="as R12 and R13",
    tags=("layout",),
)
def dp2_mb1(b: Batch, rt: Runtime):
    return b.clone(), dict(rt, dp_size=2, micro_batch_size=1)


# ------------------------------------------------------------------ segmentation (agentic)


def split_episodes(b: Batch, nseg: int = 2) -> Batch:
    """Split every episode row into ``nseg`` consecutive rows (same episode/group/reward).

    Models step-wise / per-turn training and context compaction *without* changing the
    tokens' conditioning context (each segment keeps the full prefix as prompt), so every
    token keeps the same ∇θ log π.
    """
    nb = b.clone()
    out = []
    for r in b.rows:
        T = r.T
        if T < nseg:
            out.append(copy.deepcopy(r))
            continue
        cuts = [round(T * i / nseg) for i in range(nseg + 1)]
        # uneven cut: shift the first boundary so segments differ in length
        if nseg >= 2 and cuts[1] + 1 < cuts[2]:
            cuts[1] += 1
        for s in range(nseg):
            lo, hi = cuts[s], cuts[s + 1]
            out.append(
                Row(
                    tok=r.tok[lo:hi].clone(),
                    mask=r.mask[lo:hi].clone(),
                    logp_old=r.logp_old[lo:hi].clone(),
                    logp_ref=r.logp_ref[lo:hi].clone(),
                    logp_rollout=r.logp_rollout[lo:hi].clone(),
                    reward=r.reward,
                    episode=r.episode,
                    group=r.group,
                    seg=s,
                    nseg=nseg,
                )
            )
    nb.rows = out
    return nb


@relation(
    "R15", "split each rollout into 2 rows (step-wise / compaction segments)",
    objective="episode-level objective: the rollout is the unit of reward, advantage and "
    "loss weight, so how it is cut into rows is an implementation detail",
    tags=("segmentation", "agentic"),
)
def split2(b: Batch, rt: Runtime):
    return split_episodes(b, 2), rt


@relation(
    "R16", "split each rollout into 3 rows, then micro_batch_size = 1",
    objective="as R15 and R12: segments of one rollout landing in different micro-batches",
    tags=("segmentation", "agentic", "layout"),
)
def split3_mb1(b: Batch, rt: Runtime):
    return split_episodes(b, 3), dict(rt, micro_batch_size=1)


@relation(
    "R17", "split each rollout into 2 rows, then dp_size = 2",
    objective="as R15 and R13: segments of one rollout on different DP ranks",
    tags=("segmentation", "agentic", "layout"),
)
def split2_dp2(b: Batch, rt: Runtime):
    return split_episodes(b, 2), dict(rt, dp_size=2)


@relation(
    "R18", "split each rollout into 2 rows and interleave segments of different rollouts",
    objective="as R15 and R01",
    tags=("segmentation", "agentic", "ordering"),
)
def split2_shuffle(b: Batch, rt: Runtime):
    nb = split_episodes(b, 2)
    g = torch.Generator().manual_seed(13)
    return _reorder(nb, torch.randperm(len(nb.rows), generator=g).tolist()), rt


OUT_OF_SCOPE = {
    "tokenisation round-trip": "needs the rollout engine and tokenizer, not the loss; the "
    "credit harness takes token ids as given (see docs/RELATIONS.md)",
}
