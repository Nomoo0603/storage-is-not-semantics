"""Framework-neutral description of one RL training step, and the credit probe.

A *token* is identified by an integer ``tok`` that survives batch transformations
(splitting a rollout into rows, duplicating, reordering, padding).  Two occurrences
with the same ``tok`` are the same (context, action) pair, so they share the same
``∇θ log π``.  Hence, for any loss L,

    ∇θ L = Σ_tok  c(tok) · ∇θ log π(tok),     c(tok) = Σ_{occurrences} ∂L/∂logπ

and two batches produce the same parameter gradient *for every model* iff their
per-``tok`` credit vectors ``c`` are equal.  ``credit()`` computes ``c`` exactly by
autograd with the per-occurrence log-probs as leaf tensors.

Probe points: ``logπ = logπ_old + δ(tok)``.  δ ≡ 0 is the on-policy point that most
framework tests use; δ ≠ 0 is an off-policy point (later PPO epochs / mini-batches,
async training).  δ is a deterministic function of ``tok`` so transformed batches see
identical log-probs for identical tokens.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch

DTYPE = torch.float64


@dataclass
class Row:
    """One training row (a "sample" in slime, a "sequence" in verl)."""

    tok: torch.Tensor  # [T] int64 token identities; -1 marks synthetic padding
    mask: torch.Tensor  # [T] float, 1 = trainable model token, 0 = prompt/tool/pad
    logp_old: torch.Tensor  # [T] log π_old (the trainer's recomputed old policy)
    logp_ref: torch.Tensor  # [T] reference policy (KL terms)
    logp_rollout: torch.Tensor  # [T] behaviour policy that sampled the tokens (TIS etc.)
    reward: float  # outcome reward of the *episode* this row belongs to
    episode: int  # rollout / trajectory id
    group: int  # prompt group id
    seg: int = 0  # segment index inside the episode
    nseg: int = 1  # number of segments the episode was split into

    @property
    def T(self) -> int:
        return int(self.tok.numel())


@dataclass
class Batch:
    rows: list[Row]
    meta: dict = field(default_factory=dict)

    def clone(self) -> "Batch":
        return copy.deepcopy(self)

    @property
    def n_tokens(self) -> int:
        return int(sum(r.mask.sum().item() for r in self.rows))

    def episodes(self) -> list[int]:
        seen = []
        for r in self.rows:
            if r.episode not in seen:
                seen.append(r.episode)
        return seen

    def groups(self) -> list[int]:
        seen = []
        for r in self.rows:
            if r.group not in seen:
                seen.append(r.group)
        return seen


_TABLE_SIZE = 1 << 18
_TABLES: dict = {}


def _gauss(tok: torch.Tensor, seed: int, salt: int) -> torch.Tensor:
    """Deterministic i.i.d. N(0,1) per token id: a seeded lookup table indexed by tok."""
    key = (seed, salt)
    if key not in _TABLES:
        g = torch.Generator().manual_seed(1_000_003 * seed + salt)
        _TABLES[key] = torch.randn(_TABLE_SIZE, generator=g, dtype=DTYPE)
    return _TABLES[key][tok.to(torch.int64).clamp(min=0) % _TABLE_SIZE]


@dataclass(frozen=True)
class ProbePoint:
    """Where in (logπ, logπ_old, logπ_rollout) space the gradient is read."""

    name: str
    sigma: float = 0.0  # std of δ = logπ − logπ_old per token
    mean: float = 0.0  # mean of δ (a systematic drift)
    seed: int = 0

    def delta(self, tok: torch.Tensor) -> torch.Tensor:
        if self.sigma == 0.0 and self.mean == 0.0:
            return torch.zeros(tok.shape, dtype=DTYPE)
        return self.mean + self.sigma * _gauss(tok, self.seed, salt=1)


ON_POLICY = ProbePoint("on", 0.0)
# σ=0.05 per token is a conservative off-policy point (2nd–4th PPO minibatch drift; to be
# calibrated by experiments/drift.py).  "off_clip" is large enough to activate clipping.
OFF_POLICY = ProbePoint("off", sigma=0.05, mean=0.0, seed=1)
OFF_CLIP = ProbePoint("off_clip", sigma=0.3, mean=0.0, seed=2)
DEFAULT_POINTS = (ON_POLICY, OFF_POLICY, OFF_CLIP)


def leaves(batch: Batch, point: ProbePoint) -> list[torch.Tensor]:
    """Per-row leaf tensors log π = log π_old + δ(tok) with requires_grad."""
    out = []
    for r in batch.rows:
        lp = (r.logp_old + point.delta(r.tok)).detach().clone().requires_grad_(True)
        out.append(lp)
    return out


def credit(loss_fn, batch: Batch, point: ProbePoint) -> dict[int, float]:
    """Per-token credit c(tok) = Σ_occurrences ∂L/∂logπ, for real (tok >= 0) tokens."""
    lps = leaves(batch, point)
    L = loss_fn(batch, lps)
    grads = torch.autograd.grad(L, lps, allow_unused=True)
    c: dict[int, float] = {}
    for r, g in zip(batch.rows, grads):
        if g is None:
            g = torch.zeros(r.T, dtype=DTYPE)
        for t, v in zip(r.tok.tolist(), g.detach().to(DTYPE).tolist()):
            if t < 0:
                if v != 0.0:
                    c[-1] = c.get(-1, 0.0) + abs(v)  # credit leaked onto padding: tracked
                continue
            c[t] = c.get(t, 0.0) + v
    c["__loss__"] = float(L.detach())
    return c


# ---------------------------------------------------------------- batch generators


def make_batch(
    n_groups: int = 3,
    group_size: int = 4,
    len_range: tuple[int, int] = (3, 9),
    seed: int = 0,
    reward_kind: str = "binary",
    tool_frac: float = 0.0,
    rollout_sigma: float = 0.0,
) -> Batch:
    """Random GRPO-style batch: n_groups prompts × group_size rollouts, variable lengths.

    Rewards are chosen so every group has non-zero reward variance (so std-normalised
    advantages are well defined) unless reward_kind == "constant".
    """
    g = torch.Generator().manual_seed(seed)
    rows = []
    tok = 0
    ep = 0
    for gi in range(n_groups):
        if reward_kind == "binary":
            rs = torch.randint(0, 2, (group_size,), generator=g).tolist()
            if len(set(rs)) == 1:
                rs[0] = 1 - rs[0]
            rs = [float(x) for x in rs]
        elif reward_kind == "continuous":
            rs = (torch.rand(group_size, generator=g, dtype=DTYPE) * 2 - 0.5).tolist()
        elif reward_kind == "constant":
            rs = [1.0] * group_size
        else:
            raise ValueError(reward_kind)
        for k in range(group_size):
            T = int(torch.randint(len_range[0], len_range[1] + 1, (1,), generator=g))
            toks = torch.arange(tok, tok + T, dtype=torch.int64)
            tok += T
            mask = torch.ones(T, dtype=DTYPE)
            if tool_frac > 0 and T >= 4:
                tm = torch.rand(T, generator=g) < tool_frac
                tm[0] = False
                tm[-1] = False
                mask[tm] = 0.0
            logp_old = -torch.rand(T, generator=g, dtype=DTYPE) * 3.0 - 0.05
            logp_ref = logp_old + 0.1 * torch.randn(T, generator=g, dtype=DTYPE)
            logp_roll = logp_old + rollout_sigma * torch.randn(T, generator=g, dtype=DTYPE)
            rows.append(Row(toks, mask, logp_old, logp_ref, logp_roll, rs[k], ep, gi))
            ep += 1
    return Batch(rows, meta={"group_size": group_size, "n_groups": n_groups, "next_tok": tok})
