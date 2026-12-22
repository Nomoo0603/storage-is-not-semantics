Notes (verl; no native multi-row episode, so R15-R18 feed segments as independent samples with
the rollout's reward. They are informational, not a claim verl makes):
- **dr-grpo/seq-mean-token-sum-norm R12/R13/R14/R16 `XXX`**: the divisor is `loss_mask.shape[-1]` of
  each micro-batch. Known: verl-project/verl#9130 (open PR) and #3741 -> [findings/005](findings/005-verl-drgrpo-divisor.md).
  With `loss_scale_factor` set (`+lsf` row), the micro-batch and DP relations pass. R04/R05 `sss` have
  the same cause (the divisor is the tensor width).
- **R03 `sss` in seq-mean modes**: fully masked rows count as sequences (see verl #9149, #9184).
- **reinforce++ R08**: batch whitening (intended). **grpo+kl R07/R08**: KL term (intended).
- **R09 `sss` for dr-grpo and rloo**: no std normalisation (expected).
- Singleton groups get mean 0 and std 1 (core_algos.py:314-316): an explicit fallback, not a finding.
