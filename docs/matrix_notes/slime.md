Notes (slime; native multi-row: agent segments share a rollout id):
- **R15-R18 `.XX` for gspo, gspo-wideclip, grpo+opsm**: the baseline result. GSPO's ratio and
  OPSM's KL are computed per segment, while rewards and loss weights are per rollout. The
  on-policy column passes, as proved: on-policy gradient tests cannot see this.
  Known class (SkyRL#1278, yeto#602) -> [findings/001](findings/001-slime-gspo-opsm-per-segment.md).
- **R03 `sss` (k=0.75)**: fully masked rows are counted in the per-rollout mean, and the per-token
  path adds a clamp_min phantom token. Known: slime#2560 -> [findings/004](findings/004-slime-fully-masked-rows.md).
- **reinforce++ R03/R16 `EEE`**: AssertionError "Sequence at index N is fully masked" (ppo_utils.py:587).
  Known: slime#2560 -> findings/004.
- **reinforce++ R08 `XXX`**: REINFORCE++ whitens advantages over the whole batch, so a zero-reward group
  changes everyone's advantage. Intended (batch-level baseline by design).
- **grpo+kl R07/R08 `XXX` (err ~1e-3)**: the KL term is not scaled by advantages, so it cannot be
  invariant to adding or duplicating samples. Intended.
- **dr-grpo R09 `sss`**: no std normalisation, so the scale follows the reward scale. Expected.
- **grpo-tokenloss R16 `sss` (k=0.974)**: phantom token from clamp_min on a fully masked segment (findings/004).
