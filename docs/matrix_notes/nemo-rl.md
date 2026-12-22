Notes (NeMo RL; no native multi-row, so R15-R18 are informational):
- **default GRPO R07/R09/R11 `XXX`**: per-rollout leave-one-out std. When the other N-1 rewards are
  equal, the division is skipped and that rollout stays on the raw reward scale. Documented
  (docs/guides/grpo.md:821-833) with an opt-in fix `full_group_std`. Positive control #2.
- **no-loo and dr-grpo pass every native relation** (R09 `sss`: no std).
- **sequence_mean/gspo R03 `sss`**: fully masked rows count in `global_valid_seqs`.
- **R12-R14 pass in every mode**: global counts plus `backward_loss_scale`.
