"""slime #2457: group reward normalisation over segments instead of unique rollouts.

Fix commit 58b08786 (2026-10-10, "Add sunabako agent E2E and align top-p score centering").
Pre-fix = its parent. Changed function: ``slime/data/batch_builder.py``
``BatchBuilder._post_process_rewards``, which has the same signature at both commits.

Intended objective, from the fix's own comment: "Compute prompt-group statistics over unique
rollout outcomes, then copy each rollout's advantage to all of its segments". That is GRPO
group mean/std (``std()`` is Bessel-corrected, +1e-6) per episode.

SUT (hybrid): real ``_post_process_rewards`` at the commit gives per-row advantages, and
``glue_token_loss`` turns them into a PPO-clip token-mean loss. The glue is identical at
both commits.
Data contract: slime flattens ``list[list[Sample]]`` group by group, so groups are
contiguous. R01 and R18 are therefore not claimed.
"""

from __future__ import annotations

import types
from argparse import Namespace

from benchmark.common import declare, glue_token_loss
from unitprobe.difftest import SUT
from unitprobe.loader import import_framework

META = dict(
    id="slime-2457", repo="slime", fix="58b08786", pre="58b08786^", post="58b08786",
    url="https://github.com/THUDM/slime/pull/2457",
    what="group reward normalisation counted segments, not rollouts",
    objective_source="fix comment in batch_builder.py:219-221 @58b08786",
    class_known_at_design="yes (accounting unit; findings/001 context)",
    test_added_by_fix="tests/test_grouped_rewards.py (new)",
)
HEAVY = ("megatron", "ray", "sglang", "straw", "transformer_engine", "apex", "flash_attn", "wandb",
         "tensorboard", "httpx", "deep_ep", "aiohttp", "uvicorn", "fastapi", "requests", "pybase64",
         "pylatexenc", "omegaconf", "transformers")
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", agg="token_mean")


def make_sut(root, side):
    bb = import_framework(root, "slime.data.batch_builder", stubs=HEAVY, clear_prefix="slime")
    ty = import_framework(root, "slime.utils.types", stubs=HEAVY)
    Sample = ty.Sample

    def advantages(batch):
        args = Namespace(advantage_estimator="grpo", rewards_normalization=True, grpo_std_normalization=True,
                         n_samples_per_prompt=batch.meta.get("group_size", 4),
                         rollout_batch_size=len(batch.groups()), reward_key=None)
        fake = types.SimpleNamespace(args=args, custom_reward_post_process_func=None)
        samples = []
        for r in batch.rows:
            s = Sample(group_index=r.group, index=r.episode, prompt="", tokens=[7] * 3 + [5] * r.T,
                       response_length=r.T, reward=float(r.reward), loss_mask=[int(x) for x in r.mask.tolist()])
            s.rollout_id = r.episode
            samples.append(s)
        _, rewards = bb.BatchBuilder._post_process_rewards(fake, samples)
        return rewards

    def loss(batch, lps, runtime):
        return glue_token_loss(batch, lps, advantages(batch), runtime)

    return SUT(f"slime-2457@{side}", loss, SPEC,
               declare(SPEC, multirow=True, contiguous_groups=True), multirow=True)
