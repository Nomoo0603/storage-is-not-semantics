"""verl #5417: "seq-mean-token-sum-norm" is missing its seq-mean (1/B). HELD-OUT bug for rules v4.

Fix commit b8d91ef8 (2026-02-26). Pre-fix = its parent, which already contains the verl-5366
fix (3671d37f is an ancestor of b8d91ef8^).

Changed function: ``verl/trainer/ppo/core_algos.py::agg_loss``.
- Pre-fix branch: ``loss = torch.sum(seq_losses) / loss_scale_factor * dp_size``, with no
  division by the global batch size.
- Post-fix: "seq-mean-token-sum-norm" shares the "seq-mean-token-sum" branch,
  ``masked_sum(seq_losses, seq_mask) / global_batch_size * dp_size``, then divides by
  ``loss_scale_factor``. If that factor is None it defaults to the horizon
  ``loss_mask.shape[-1]``.

Intended objective: the PR says it "fixes the 'seq-mean' semantics in
'seq-mean-token-sum-norm', which is missing in the previous implementation". That is Dr.
GRPO: (1/B) sum over sequences of the token-sum, divided by a constant C. In spec terms:
``agg=seq_mean_token_sum_norm, norm_len=C``.

Configuration (pre-registered in HELDOUT.md): C = 16. C = None raises at the pre-fix commit,
so a constant C is the only setting valid at both sides. Vanilla PPO-clip 0.2 per token,
GRPO advantages.

SUT: identical to verl-5366 (real ``agg_loss`` + ``masked_sum``, FSDP-engine glue, DP
average). Only the mode's objective differs.

Expected by construction (HELDOUT.md): the pre-fix gradient is B times the intended one. That
is a pure positive rescaling, so it is a predicted miss for every arm.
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
    id="verl-5417", repo="verl", fix="b8d91ef8", pre="b8d91ef8^", post="b8d91ef8",
    url="https://github.com/volcengine/verl/pull/5417",
    what='agg_loss "seq-mean-token-sum-norm" missing the seq-mean 1/B: gradient scales as B',
    objective_source="PR #5417 text (seq-mean semantics); Dr. GRPO",
    class_known_at_design="yes (DP/GA aggregation class; polgrad registers the padded-width default)",
    test_added_by_fix="see diff",
    held_out=True,
)
EXPORT_PATHS = ("verl/trainer/ppo/core_algos.py", "verl/utils/torch_functional.py")
C = 16.0
CLIP = 0.2
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", clip_low=CLIP, clip_high=CLIP,
            agg="seq_mean_token_sum_norm", norm_len=C)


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

    return SUT(f"verl-5417@{side}", loss, SPEC, declare(SPEC, multirow=False, contiguous_groups=False),
               multirow=False)
