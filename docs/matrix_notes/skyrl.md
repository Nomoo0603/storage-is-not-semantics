Notes (SkyRL step-wise trajectories; native multi-row):
- **token_mean, dppo/prompt_mean, cispo, rloo pass every relation at every point, including
  split/DP/micro-batch**. Negative result: one step-level normaliser folded into the advantages.
- **grpo/sequence_mean, gspo/sequence_mean R15-R18 `XXX`**, **seq_mean_token_sum_norm `sss`**,
  **gspo/token_mean R15-R18 `.XX`**: all listed in SkyRL#1278 (open) as incompatible with step-wise
  training; the guardrails in draft PR #1432 are not merged at the pinned commit.
- **default (use_kl_loss) and grpo+kl R15-R18 `XXX`** (err 1.6e-4 at coef 0.001; 4.3e-3 at 0.05): the KL
  loss is always a mean over rows, which are steps. Not in #1278 or #1432 -> extension,
  [findings/003](findings/003-skyrl-kl-loss-stepwise.md).
- **default R09/R11**: KL plus a mean-only baseline. The relation mixes two terms (intended).
- **token_mean_legacy R12/R14/R16**: documented legacy; rejected in step-wise mode (utils.py:699).
