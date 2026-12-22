"""OpenRLHF 1b23ecf "Fix sequence-level loss for GSPO" (2025-07-31).

Pre-fix = its parent.
- ``openrlhf/models/loss.py`` ``PolicyLoss`` broadcast the GSPO sequence ratio to every token
  and then took a **token** mean (``token_level_loss=True``, the constructor default). The
  actor never overrides it (ppo_actor.py:71-76 @parent).
- So every sequence was weighted by its length.
- The fix forces ``token_level_loss=False`` for GSPO: a per-sequence mean, then the mean over
  sequences.

Intended objective: GSPO (Zheng et al. 2025, arXiv 2507.18071) is a sequence-level objective,
an average over sequences of min(s_i A_i, clip(s_i) A_i). The fix's own comment says "GSPO
requires sequence-level loss". Clip = the actor's default eps 0.2/0.2 (``--eps_clip_low_high``).

SUT:
- **Real code at the commit:** ``PolicyLoss`` and ``masked_mean``, constructed exactly as
  ppo_actor.py does (no token_level_loss argument) with policy_loss_type="gspo".
- **Glue:** reference GRPO advantages.
- One forward pass over the whole batch. Accumulation across micro-batches and ranks
  (DeepSpeed) is not emulated for this SUT, so no layout relation is claimed.
"""
from __future__ import annotations

import torch

from benchmark.common import declare
from unitprobe.adapters.base import pad_stack
from unitprobe.batch import DTYPE
from unitprobe.difftest import SUT
from unitprobe.loader import extract_functions
from unitprobe.spec import DEFAULT, _episodes, advantages as ref_adv

META = dict(
    id="openrlhf-gspo", repo="OpenRLHF", fix="1b23ecf", pre="1b23ecf^", post="1b23ecf",
    url="https://github.com/OpenRLHF/OpenRLHF/commit/1b23ecf",
    what="GSPO loss token-mean (length-weighted) instead of sequence-mean",
    objective_source="GSPO paper eq.; fix comment loss.py @1b23ecf",
    class_known_at_design="yes (aggregation class)", test_added_by_fix="none",
)
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="gspo_seq", clip_low=0.2, clip_high=0.2)


def make_sut(root, side):
    ns = {"torch": torch, "nn": torch.nn, "Optional": __import__("typing").Optional,
          "Tuple": __import__("typing").Tuple}
    extract_functions(root / "openrlhf/models/utils.py", ["masked_mean"], ns)
    extract_functions(root / "openrlhf/models/loss.py", ["PolicyLoss"], ns)
    fn = ns["PolicyLoss"](clip_eps_low=0.2, clip_eps_high=0.2, dual_clip=None, policy_loss_type="gspo")

    def loss(batch, lps, runtime):
        eps = _episodes(batch, lps)
        A = ref_adv(eps, dict(DEFAULT, **SPEC))
        keys = list(eps)
        W = max(eps[k]["lp"].numel() for k in keys)
        lp = pad_stack([eps[k]["lp"] for k in keys], width=W)
        old = pad_stack([eps[k]["old"] for k in keys], width=W)
        m = pad_stack([eps[k]["mask"] for k in keys], width=W)
        adv = torch.tensor([A[k] for k in keys], dtype=DTYPE).unsqueeze(-1) * m
        live = m.sum(-1) > 0
        out, _, _ = fn(lp[live], old[live], adv[live], action_mask=m[live])
        return out

    return SUT(f"openrlhf-gspo@{side}", loss, SPEC,
               declare(SPEC, multirow=False, contiguous_groups=False, layout_invariant=False), multirow=False)
