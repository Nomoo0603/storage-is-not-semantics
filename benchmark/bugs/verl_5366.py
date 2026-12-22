"""verl #5366: "seq-mean-token-sum-norm" loss aggregation not cancelled against the DP mean.

Fix commit 3671d37f (2026-02-24). Pre-fix = its parent. Changed function:
``verl/trainer/ppo/core_algos.py::agg_loss`` (lines 1025-1080 at 3671d37f^). Pre-fix branch:

    seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)
    if loss_scale_factor is None:
        loss_scale_factor = loss_mask.shape[-1]
    loss = torch.sum(seq_losses) / loss_scale_factor            # no "* dp_size"

The fix adds ``* dp_size`` (as every other mode already had), raises when
``loss_scale_factor`` is None, and raises when ``dp_size > 1`` without global batch info.

Intended objective: ``agg_loss`` docstring at both commits: "Aggregate the loss across global
batch to ensure the loss is invariant to fsdp/megatron parallelism"; PR conclusion: "The
design principle of `agg_loss` is to be parallelism-invariant." With a constant
``loss_scale_factor`` C the objective is sum over all response tokens of the per-token loss,
divided by C (Dr. GRPO style), i.e. spec ``agg=token_sum, scale=1/C``.

Configuration (pre-registered in LOG.md before the run): loss_agg_mode
"seq-mean-token-sum-norm", loss_scale_factor C = 16 (a constant, the only setting the
post-fix code accepts), vanilla PPO-clip 0.2 per token, GRPO advantages.

SUT (hybrid):
- **Real code at the commit:** ``agg_loss`` (core_algos.py) and ``masked_sum``
  (verl/utils/torch_functional.py), source unchanged.
- **Glue (same at both commits), mirroring the FSDP engine path at 3671d37f^:**
  ``transformer_impl.py::forward_backward_batch`` all-reduces ``batch_num_tokens`` over DP,
  sets ``dp_size``, and calls ``loss.backward()`` per micro-batch with no further scaling;
  ``workers/utils/losses.py::ppo_loss`` passes ``dp_size``, ``batch_num_tokens``,
  ``global_batch_size`` and ``loss_scale_factor`` into ``agg_loss``. FSDP averages gradients
  over DP ranks (emulated: total / dp). Each micro-batch is right-padded to its own longest
  row. Per-token loss is vanilla PPO-clip with reference GRPO advantages.

Expected by construction (stated before running): the pre-fix gradient at dp = d is the
correct gradient times 1/d, a pure positive rescaling. The frozen method counts a pure
rescaling as ``scale``, not as a detection, so this bug is a pre-registered miss for every
arm unless something else differs.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import torch

from benchmark.common import declare
from unitprobe.adapters.base import chunks, contiguous_shards
from unitprobe.batch import DTYPE
from unitprobe.difftest import SUT
from unitprobe.loader import extract_functions
from unitprobe.spec import DEFAULT, _episodes, advantages as ref_adv

META = dict(
    id="verl-5366", repo="verl", fix="3671d37f", pre="3671d37f^", post="3671d37f",
    url="https://github.com/volcengine/verl/pull/5366",
    what='agg_loss "seq-mean-token-sum-norm" missing "* dp_size": gradient scales as 1/dp',
    objective_source="agg_loss docstring (parallelism-invariant) @3671d37f^ and @3671d37f; PR #5366 text",
    class_known_at_design="yes (DP/GA aggregation class; polgrad registers the padded-width default)",
    test_added_by_fix="none found in the diff",
)
EXPORT_PATHS = ("verl/trainer/ppo/core_algos.py", "verl/utils/torch_functional.py")
C = 16.0
CLIP = 0.2
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", clip_low=CLIP, clip_high=CLIP,
            agg="token_sum", scale=1.0 / C)


def make_sut(root, side):
    tf = extract_functions(root / "verl/utils/torch_functional.py", ["masked_sum"], {"torch": torch})
    ns = {"torch": torch, "Optional": Optional, "verl_F": SimpleNamespace(masked_sum=tf["masked_sum"])}
    extract_functions(root / "verl/trainer/ppo/core_algos.py", ["agg_loss"], ns)
    agg_loss = ns["agg_loss"]

    def loss(batch, lps, runtime):
        A = ref_adv(_episodes(batch, lps), dict(DEFAULT, **SPEC))
        dp = runtime.get("dp_size", 1)
        n_tok = int(sum(float(r.mask.sum()) for r in batch.rows))
        n_seq = int(sum(1 for r in batch.rows if float(r.mask.sum()) > 0))
        total = torch.zeros((), dtype=DTYPE)
        for shard in contiguous_shards(len(batch.rows), dp):
            for mb in chunks(shard, runtime.get("micro_batch_size")):
                if not mb:
                    continue
                Tm = max(batch.rows[i].T for i in mb)
                mats, masks = [], []
                for i in mb:
                    r = batch.rows[i]
                    ratio = (lps[i] - r.logp_old).exp()
                    a = float(A[r.episode])
                    l = torch.maximum(-a * ratio, -a * ratio.clamp(1 - CLIP, 1 + CLIP))
                    pad = Tm - r.T
                    mats.append(torch.cat([l, torch.zeros(pad, dtype=DTYPE)]))
                    masks.append(torch.cat([r.mask.to(DTYPE), torch.zeros(pad, dtype=DTYPE)]))
                L = agg_loss(loss_mat=torch.stack(mats), loss_mask=torch.stack(masks),
                             loss_agg_mode="seq-mean-token-sum-norm", dp_size=dp,
                             batch_num_tokens=n_tok, global_batch_size=n_seq, loss_scale_factor=C)
                total = total + L
        return total / dp  # FSDP gradient average over DP ranks

    return SUT(f"verl-5366@{side}", loss, SPEC, declare(SPEC, multirow=False, contiguous_groups=False),
               multirow=False)
