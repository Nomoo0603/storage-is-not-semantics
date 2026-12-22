"""Minimal reproducer for finding 008 (findings/008-verl-multitraj-rs-final-output.md).

Written for an issue draft. The draft was dropped on 2026-12-16: verl PR #8754 (0d0c17b1)
already fixes the bug. The snippet is kept as a pre/post check (issue_snippet_raw.txt,
raw_pr8754_fix.txt).

Self-contained: needs only an environment where `import verl` works (CPU is enough).
Calls verl's own functions in the V1 trainer's order: rollout correction (step 2), then
the multi-trajectory GRPO advantage (step 3).

2 sessions in one GRPO group, 2 outputs per session (index 0 = earlier, 1 = final).
Final-output rewards: session 0 -> 1, session 1 -> 0.
We give ONE output a large rollout/old log-prob mismatch so that sequence-level
rejection sampling (seq_mean_k3) rejects exactly that output, and print the advantage of
the *other* output of session 0, which is not rejected.
"""
import numpy as np
import torch

from verl.protocol import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories

L = 4  # padded response length; every output has 3 live tokens


def run(reject=None):
    keys, mask, rew, old, roll = [], [], [], [], []
    for s, reward in enumerate([1.0, 0.0]):
        for idx in (0, 1):
            m = torch.tensor([1.0, 1.0, 1.0, 0.0])
            r = torch.zeros(L)
            if idx == 1:
                r[2] = reward  # reward on the final output's last live token
            lp = torch.full((L,), -1.0)
            keys.append(f"p0_{s}_{idx}")  # {uid}_{session_id}_{index}
            mask.append(m)
            rew.append(r)
            old.append(lp)
            roll.append(lp - 2.0 if (s, idx) == reject else lp.clone())
    data = DataProto.from_dict(
        tensors={
            "response_mask": torch.stack(mask),
            "token_level_rewards": torch.stack(rew),
            "old_log_probs": torch.stack(old),
            "rollout_log_probs": torch.stack(roll),
        },
        non_tensors={"uid": np.array(["p0"] * len(keys), dtype=object)},
    )
    cfg = {"rollout_is": None, "rollout_rs": "seq_mean_k3", "rollout_rs_threshold": 0.1}
    data, _ = compute_rollout_correction_and_add_to_batch(data, cfg)
    data = compute_advantage_for_multi_trajectories(
        data, batch_keys=keys, adv_estimator=core_algos.AdvantageEstimator.GRPO,
        num_repeat=1, norm_adv_by_std_in_grpo=True, config=None,
    )
    live = data.batch["response_mask"].sum(-1).int().tolist()
    adv = data.batch["advantages"][:, 0].tolist()  # every live row is live at position 0
    return dict(zip(keys, zip(live, adv)))


for name, reject in [("no output rejected", None),
                     ("final output of session 0 rejected", (0, 1)),
                     ("earlier output of session 0 rejected", (0, 0))]:
    out = run(reject)
    print(f"{name}:")
    for k, (n, a) in out.items():
        print(f"  {k}  live_tokens={n}  advantage={a:+.6f}")
