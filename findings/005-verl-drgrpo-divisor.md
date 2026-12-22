# 005: verl Dr.GRPO (`seq-mean-token-sum-norm`) divides by the micro-batch's tensor width (KNOWN)

**Status:** KNOWN and credited. verl-project/verl#9130 (open PR, 2026-12-08, xinxuxin) describes the
same mechanism and fixes it. There is also an older issue, #3741 (open, 2025-10-13). The harness
found it independently: positive control #3.
**Evidence level:** 2 (harness cells on the real `ppo_loss` with nested tensors).
**Pinned:** verl `6e278ed7`. The repository moved from volcengine/verl to verl-project/verl.

## What the harness saw
`dr-grpo/seq-mean-token-sum-norm` fails R12, R13, R14 and R16 with direction changes (err up to
1.7). With an explicit `loss_scale_factor` (the `+lsf` row), every micro-batch and DP relation
passes. R04 (wider padding) and R05 (masked tool tokens) are scale-only for the same reason:
the divisor is `loss_mask.shape[-1]`.

Objective: the Dr.GRPO objective, a sum of token losses divided by one constant (the max
response length). It is exact. The effect is per-token, because samples in different
micro-batches get different weights.

## Prior art
- #9130's description gives the same toy: lengths 2 and 8, -0.0625 vs -0.25.
- `actor.yaml` documents "If null, uses response_length". The V1 jagged path does not do that.
- Related: #9184 (seq-mean valid-sequence count across DP), #9149 (0/0 on fully masked
  batches), #4721 (grad-accumulation tests).
- Searches: "loss_scale_factor", "seq-mean-token-sum-norm",
  "seq_mean_token_sum_norm micro batch", "dr grpo normalization".

Nothing to draft: #9130 already fixes it.
