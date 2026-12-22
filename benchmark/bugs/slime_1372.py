"""slime #1372 "Fix: Apply loss mask to KL in REINFORCE++ returns calculation" (16644191,
2026-01-18). HELD-OUT bug for rules v4.

Pre-fix = its parent. Changed function: ``slime/utils/ppo_utils.py::get_reinforce_plus_plus_returns``.
- Pre-fix: ``token_level_rewards = -kl_coef * full_kl_response``. The per-token KL penalty
  applies at every response position, including loss-masked (tool / environment) tokens,
  and the discounted return carries it to every earlier token.
- Post-fix: ``masked_kl = full_kl_response * full_mask``, so only model tokens are penalised.

Intended objective (fix title; REINFORCE++, arXiv 2501.03262): per-token returns with a KL
penalty on model-generated (loss-mask) tokens and the sequence reward on the last
loss-mask token. Then, because slime requires ``--normalize-advantages`` for this
estimator (arguments.py:1542 @16644191), the returns are whitened over all loss-mask tokens
of the rollout batch. Spec: ``adv="rpp_returns"``, the held-out spec.py addition.

Config (pre-registered in HELDOUT.md):
- ``--advantage-estimator reinforce_plus_plus --normalize-advantages``.
- ``--kl-coef 0.01``. The default is 0.0, which removes the term and the bug; no value is
  documented, so 0.01 is a small paper-scale choice.
- ``--kl-loss-type k1`` (the default), ``--gamma 1.0`` (the default), cp_size 1.
- ``--calculate-per-token-loss`` (a documented flag): the glue aggregates by global token
  mean.

SUT (hybrid):
- **Real code at the commit** (``extract_functions``):
  - ``get_reinforce_plus_plus_returns`` and ``compute_approx_kl`` (ppo_utils.py).
  - ``distributed_masked_whiten`` (distributed_utils.py; float32 one-pass variance, as
    noted in findings/007).
  - ``megatron.core.mpu`` is emulated with context-parallel world size 1.
  - ``dist.all_reduce`` is the identity: one rank holds the whole batch, which is what DP
    whitening over the full DP group computes.
- **Glue (same at both sides):**
  - The call sequence of ``compute_advantages_and_returns``
    (megatron_utils/loss.py:290-300, 345-385 @16644191).
  - KL is computed from the rollout ``log_probs`` (= logp_old) vs ``ref_log_probs``.
  - Rewards are float32 (``torch.tensor(rewards, dtype=torch.float32)``, as loss.py does).
  - Per-token PPO-clip 0.2 and a global token mean (``glue_token_loss_pt``).
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import torch

from benchmark.common import declare, glue_token_loss_pt
from unitprobe.difftest import SUT
from unitprobe.loader import emulate_module, extract_functions

META = dict(
    id="slime-1372", repo="slime", fix="16644191", pre="16644191^", post="16644191",
    url="https://github.com/THUDM/slime/pull/1372",
    what="REINFORCE++ returns: per-token KL penalty also applied at loss-masked (tool) tokens",
    objective_source="fix title; REINFORCE++ paper; slime arguments.py:1542 (normalisation required)",
    class_known_at_design="partly (masking class: R05 inserts masked tool tokens)",
    test_added_by_fix="none in the diff",
    held_out=True,
)
EXPORT_PATHS = ("slime/utils/ppo_utils.py", "slime/utils/distributed_utils.py")
BETA, GAMMA = 0.01, 1.0
SPEC = dict(adv="rpp_returns", rpp_kl="k1", rpp_kl_coef=BETA, rpp_gamma=GAMMA, rpp_whiten=True,
            pg="ppo_clip", clip_low=0.2, clip_high=0.2, agg="token_mean")


class _Dist:
    ProcessGroup = object

    @staticmethod
    def all_reduce(t, group=None, op=None):  # one rank holds the whole DP batch
        return None


def make_sut(root, side):
    emulate_module("megatron")
    emulate_module("megatron.core", mpu=NS(get_context_parallel_world_size=lambda: 1))
    ns = {"torch": torch, "dist": _Dist}
    extract_functions(root / "slime/utils/ppo_utils.py", ["compute_approx_kl", "get_reinforce_plus_plus_returns"], ns)
    extract_functions(root / "slime/utils/distributed_utils.py", ["distributed_masked_whiten"], ns)

    def loss(batch, lps, runtime):
        rows = batch.rows
        if any(float(r.mask.sum()) == 0 for r in rows):
            # slime's own domain: get_reinforce_plus_plus_returns asserts that no sequence is
            # fully masked ("Sequence at index {i} is fully masked."), at both commits.
            raise NotImplementedError("N/A: slime asserts no fully-masked sequence (ppo_utils.py)")
        kl = [ns["compute_approx_kl"](r.logp_old, r.logp_ref, kl_loss_type="k1") for r in rows]
        rewards = torch.tensor([float(r.reward) for r in rows], dtype=torch.float32)
        masks = [r.mask.to(torch.float32) for r in rows]
        returns = ns["get_reinforce_plus_plus_returns"](
            rewards=rewards, kl=kl, loss_masks=masks, response_lengths=[r.T for r in rows],
            total_lengths=[r.T + 1 for r in rows], kl_coef=BETA, gamma=GAMMA)
        advantages = [g for g in returns]
        all_advs, all_masks = torch.cat(advantages), torch.cat(masks)
        white = ns["distributed_masked_whiten"](all_advs, all_masks, process_group=None, shift_mean=True)
        adv_rows = list(torch.split(white, [a.size(0) for a in advantages]))
        return glue_token_loss_pt(batch, lps, adv_rows, runtime)

    return SUT(f"slime-1372@{side}", loss, SPEC, declare(SPEC, multirow=False, contiguous_groups=False),
               multirow=False)
