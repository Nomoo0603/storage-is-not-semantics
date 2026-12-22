"""SkyRL #1507: step-wise advantage broadcast through the *last* step's response mask.

Fix commit 76b71878 (2026-04-13). Pre-fix = its parent.
- Changed statements: ``skyrl/train/trainer.py`` ``RayPPOTrainer.compute_advantages_and_returns``,
  from ``token_level_rewards = data["rewards"]`` to ``data["advantages"] = advantages``.
- Pre-fix, the estimator ran with the last step's response mask and the result was broadcast
  to every step. Earlier steps' tokens at positions beyond the last step's length therefore
  got advantage 0.

Intended objective: from the fix's comment and docs/tutorials/step-wise-training.mdx, "a
single scalar advantage that is broadcast uniformly to every step's response tokens", i.e.
GRPO per trajectory.

SUT (hybrid):
- **Real code at the commit:** the extracted statements, plus
  ``ppo_utils.compute_advantages_and_returns``.
- **Glue:** per-token PPO-clip and a global token mean (``glue_token_loss_pt``).
- **Data contract:** the steps of a trajectory are contiguous and ``is_last_step`` marks the
  last one. The SUT sorts rows into that order, as SkyRL's generator emits them.
"""
from __future__ import annotations

import typing
from types import SimpleNamespace as NS

import numpy as np
import torch

from benchmark.common import declare, glue_token_loss_pt
from unitprobe.adapters.base import pad_stack
from unitprobe.adapters.skyrl import HEAVY
from unitprobe.difftest import SUT
from unitprobe.loader import emulate_module, extract_statements, import_framework

META = dict(
    id="skyrl-1507", repo="SkyRL", fix="76b71878", pre="76b71878^", post="76b71878",
    url="https://github.com/NovaSky-AI/SkyRL/pull/1507",
    what="step-wise: earlier steps got advantage 0 beyond the last step's length",
    objective_source="fix comment trainer.py + docs/content/docs/tutorials/step-wise-training.mdx @76b71878",
    class_known_at_design="partly (accounting unit; SkyRL step-wise studied in findings/003)",
    test_added_by_fix="tests/train/test_trainer.py (+84), tests/train/step_wise/test_config.py",
)
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", agg="token_mean")


class _Data(dict):
    metadata: dict


def make_sut(root, side):
    emulate_module("ray", remote=lambda x: x, is_initialized=lambda: False)
    pu = import_framework(root, "skyrl.backends.skyrl_train.utils.ppo_utils", stubs=HEAVY, clear_prefix="skyrl")
    code, lo, hi = extract_statements(root / "skyrl/train/trainer.py", "RayPPOTrainer.compute_advantages_and_returns",
                                      'token_level_rewards = data["rewards"]', 'data["advantages"] = advantages')
    algo = NS(advantage_estimator="grpo", grpo_norm_by_std=True, gamma=1.0, lambd=1.0, epsilon=1e-6,
              # fields some estimators read from config at either commit
              norm_adv_by_std_in_grpo=True)

    def loss(batch, lps, runtime):
        order = sorted(range(len(batch.rows)),
                       key=lambda i: (min(j for j, q in enumerate(batch.rows) if q.group == batch.rows[i].group),
                                      min(j for j, q in enumerate(batch.rows) if q.episode == batch.rows[i].episode),
                                      batch.rows[i].seg))
        rows = [batch.rows[i] for i in order]
        B, W = len(rows), max(r.T for r in rows)
        rewards = torch.zeros(B, W)
        for k, r in enumerate(rows):
            rewards[k, r.T - 1] = float(r.reward)
        last = [r.seg == r.nseg - 1 for r in rows]
        data = _Data(rewards=rewards, response_mask=pad_stack([torch.ones(r.T) for r in rows], width=W),
                     loss_mask=pad_stack([r.mask.float() for r in rows], width=W), values=None,
                     is_last_step=torch.tensor(last))
        data.metadata = {"uids": [f"g{r.group}" for r in rows], "is_last_step": last}
        fself = NS(cfg=NS(generator=NS(step_wise_trajectories=True), trainer=NS(algorithm=algo)))
        ns = {"self": fself, "data": data, "np": np, "torch": torch, "ppo_utils": pu,
              "List": typing.List, "Optional": typing.Optional}
        exec(code, ns)
        adv_sorted = ns["advantages"]
        adv_rows = [None] * B
        for k, i in enumerate(order):
            adv_rows[i] = adv_sorted[k, : rows[k].T].to(torch.float64)
        return glue_token_loss_pt(batch, lps, adv_rows, runtime)

    return SUT(f"skyrl-1507@{side}", loss, SPEC, declare(SPEC, multirow=True, contiguous_groups=False),
               multirow=True)
