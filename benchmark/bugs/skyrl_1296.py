"""SkyRL #1296 "Implement loss reduction via advantage normalization and fix `token_mean`
reduction strategy" (bf243b8d, 2026-03-31). HELD-OUT bug for rules v4.

Pre-fix = its parent.
- ``ppo_utils.reduce_loss(..., "token_mean")`` is a ``masked_mean`` over the micro-batch.
  The worker backpropagates each micro-batch, then ``optim_step`` multiplies the gradients
  by 1 / (micro-batches accumulated) (worker.py:706-708, 928-931 @bf243b8d^).
- The result is a mean of per-micro-batch token means.

Post-fix:
- The trainer divides the advantages by the mini-batch's total loss-token count
  (``apply_loss_reduction_to_advantages_minibatch``, called at trainer.py:1077 @bf243b8d).
- ``reduce_loss`` is a plain masked sum.
- The worker multiplies the policy loss by dp_size to undo the DP gradient mean
  (worker.py:886-890 @bf243b8d), and ``optim_step`` no longer rescales.

Intended objective (PR text): "Average loss per token across the entire mini-batch ... the
denominator is the total token count across the full mini-batch, so the gradient is
independent of how the minibatch is split into micro-batches."

Config (pre-registered in HELDOUT.md before the run):
- policy_loss_type "regular" (PPO clip 0.2/0.2), loss_reduction "token_mean".
- **use_kl_loss False**, no entropy loss, no rollout logprobs (so off-policy correction is a
  no-op).
- The KL-loss default (use_kl_loss True, k3, 0.001) is **not tested**. The KL term is a
  per-sequence token-mean whose micro-batch weighting this fix changed (microbatch_weight)
  and #2340 (9876c002) changed again; testing it is a separate question. Disclosed in
  HELDOUT.md.

SUT (hybrid):
- **Real code at the commit:**
  - ``ppo_utils`` imported whole: the "regular" policy loss from ``PolicyLossRegistry``,
    ``reduce_loss`` and ``masked_mean``.
  - Post side: ``apply_loss_reduction_to_advantages_minibatch``.
- **Glue that differs by side, transcribed from worker.py at each commit** (the fix changes
  these lines, so they cannot be shared):
  - pre: gradient × 1/(this rank's micro-batch count).
  - post: loss × dp_size.
- **Shared glue:**
  - Reference GRPO advantages broadcast to tokens.
  - The whole batch is one mini-batch (one optimizer step).
  - Contiguous DP shards, then micro-batches of ``micro_batch_size`` rows
    (``BatchIterator``), right-padded to the micro-batch's longest row.
  - The FSDP gradient mean over DP.
- **Domain:** shards with unequal micro-batch counts are N/A, as for openrlhf-df78645.
  FSDP ranks must issue the same number of backward reduce-scatters.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import torch

from benchmark.common import declare
from unitprobe.adapters.base import chunks, contiguous_shards
from unitprobe.adapters.skyrl import HEAVY
from unitprobe.batch import DTYPE
from unitprobe.difftest import SUT
from unitprobe.loader import emulate_module, import_framework
from unitprobe.spec import DEFAULT, _episodes, advantages as ref_adv

META = dict(
    id="skyrl-1296", repo="SkyRL", fix="bf243b8d", pre="bf243b8d^", post="bf243b8d",
    url="https://github.com/NovaSky-AI/SkyRL/pull/1296",
    what="token_mean averaged per micro-batch (mean of micro-batch token means) instead of over the mini-batch",
    objective_source="PR #1296 text; apply_loss_reduction_to_advantages_minibatch docstring @bf243b8d",
    class_known_at_design="yes (GA aggregation class: transformers-ga)",
    test_added_by_fix="tests/backends/skyrl_train/utils/test_ppo_utils.py, workers/test_worker_utils.py",
    held_out=True,
)
CLIP = 0.2
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", clip_low=CLIP, clip_high=CLIP,
            agg="token_mean")


def make_sut(root, side):
    emulate_module("ray", remote=lambda x: x, is_initialized=lambda: False)
    pu = import_framework(root, "skyrl.backends.skyrl_train.utils.ppo_utils", stubs=HEAVY, clear_prefix="skyrl")
    policy_loss_fn = pu.PolicyLossRegistry.get("regular")
    cfg = NS(policy_loss_type="regular", loss_reduction="token_mean", eps_clip_low=CLIP, eps_clip_high=CLIP,
             clip_ratio_c=3.0, max_seq_len=None, off_policy_correction=NS())

    def padded(batch, lps, idx, adv_rows):
        W = max(batch.rows[i].T for i in idx)
        z = lambda n: torch.zeros(n, dtype=DTYPE)
        lp = torch.stack([torch.cat([lps[i], z(W - batch.rows[i].T)]) for i in idx])
        old = torch.stack([torch.cat([batch.rows[i].logp_old, z(W - batch.rows[i].T)]) for i in idx])
        m = torch.stack([torch.cat([batch.rows[i].mask.to(DTYPE), z(W - batch.rows[i].T)]) for i in idx])
        adv = torch.stack([torch.cat([adv_rows[i], z(W - batch.rows[i].T)]) for i in idx])
        return lp, old, adv, m

    def loss(batch, lps, runtime):
        A = ref_adv(_episodes(batch, lps), dict(DEFAULT, **SPEC))
        dp = runtime.get("dp_size", 1)
        mbs = runtime.get("micro_batch_size")
        n = len(batch.rows)
        per_rank = [chunks(s, mbs) if s else [] for s in contiguous_shards(n, dp)]
        counts = {len(p) for p in per_rank}
        if len(counts) != 1 or 0 in counts:
            raise NotImplementedError("N/A: DP shards with unequal micro-batch counts (FSDP ranks must match)")
        adv_rows = [float(A[r.episode]) * torch.ones(r.T, dtype=DTYPE) for r in batch.rows]
        if side == "post":
            # trainer._normalize_advantages: one call on the whole mini-batch, before the DP split
            allidx = list(range(n))
            _, _, adv_full, m_full = padded(batch, lps, allidx, adv_rows)
            norm = pu.apply_loss_reduction_to_advantages_minibatch(
                advantages=adv_full, loss_mask=m_full, loss_reduction="token_mean",
                micro_batch_size=mbs or n, max_seq_len=None)
            adv_rows = [norm[i, : batch.rows[i].T] for i in allidx]
        total = torch.zeros((), dtype=DTYPE)
        for mbs_of_rank in per_rank:
            rank_total = torch.zeros((), dtype=DTYPE)
            for mb in mbs_of_rank:
                lp, old, adv, m = padded(batch, lps, mb, adv_rows)
                pl, _ = policy_loss_fn(lp, old, adv, config=cfg, loss_mask=m, rollout_logprobs=None)
                if side == "post":
                    pl = pl * dp  # worker.py:886-890 @bf243b8d
                rank_total = rank_total + pl
            if side == "pre":
                rank_total = rank_total * (1.0 / len(mbs_of_rank))  # worker.py:928-931 @bf243b8d^
            total = total + rank_total
        return total / dp  # FSDP gradient mean over DP

    return SUT(f"skyrl-1296@{side}", loss, SPEC, declare(SPEC, multirow=False, contiguous_groups=False),
               multirow=False)
