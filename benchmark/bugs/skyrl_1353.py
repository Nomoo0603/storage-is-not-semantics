"""SkyRL #1353: ``@torch.no_grad()`` on ``compute_approx_kl`` made the KL *loss* gradient zero.

Fix commit 9d7bca91 (2026-03-20). Pre-fix = its parent.
- Pre-fix: ``skyrl/backends/skyrl_train/utils/ppo_utils.py`` decorates ``compute_approx_kl``
  with ``@torch.no_grad()``.
- The worker uses it for the KL loss (``use_kl_loss=True``), so the loss **value** includes
  the KL term, but its gradient does not.
- The fix removes the decorator and adds ``no_grad`` only around the KL-in-reward call.

Intended objective: GRPO + PPO-clip + β·KL(k3) as a loss.
- At the pre-fix commit's config defaults (config.py:330-336) ``use_kl_loss=True``,
  ``kl_loss_coef=0.001`` and ``kl_estimator_type="k3"``.
- So the bug is on the **default** path.

SUT (hybrid):
- **Real code at the commit:** ``compute_approx_kl`` from ppo_utils.
- **Glue:** reference GRPO advantages, PPO-clip, and a global token mean of
  pg + 0.001·kl (``glue_token_loss_pt``).
"""
from __future__ import annotations

from benchmark.common import declare, glue_token_loss_pt, ref_adv_rows
from unitprobe.adapters.skyrl import HEAVY
from unitprobe.difftest import SUT
from unitprobe.loader import emulate_module, import_framework

META = dict(
    id="skyrl-1353", repo="SkyRL", fix="9d7bca91", pre="9d7bca91^", post="9d7bca91",
    url="https://github.com/NovaSky-AI/SkyRL/pull/1353",
    what="KL loss had zero gradient (no_grad decorator); loss value unchanged",
    objective_source="config.py:330-336 @9d7bca91^ (use_kl_loss=True, kl_loss_coef=0.001, k3)",
    class_known_at_design="no", test_added_by_fix="none in the fix commit",
)
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", agg="token_mean",
            kl="k3", kl_coef=0.001, kl_agg="token_mean")


def make_sut(root, side):
    emulate_module("ray", remote=lambda x: x, is_initialized=lambda: False)
    pu = import_framework(root, "skyrl.backends.skyrl_train.utils.ppo_utils", stubs=HEAVY, clear_prefix="skyrl")

    def loss(batch, lps, runtime):
        adv = ref_adv_rows(batch, lps, SPEC)
        kl = lambda i, lp: 0.001 * pu.compute_approx_kl(lp, batch.rows[i].logp_ref, kl_estimator_type="k3")
        return glue_token_loss_pt(batch, lps, adv, runtime, extra=kl)

    return SUT(f"skyrl-1353@{side}", loss, SPEC, declare(SPEC, multirow=True, contiguous_groups=False),
               multirow=True)
