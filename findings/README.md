# Findings

| # | framework | what | status | evidence |
|---|---|---|---|---|
| [001](001-slime-gspo-opsm-per-segment.md) | slime | GSPO/OPSM per segment, weights per rollout | baseline; known class (SkyRL#1278, yeto#602); not filed in slime | 3 + toy learning effect |
| [002](002-miles-gspo-opsm-per-sibling.md) | miles | same pattern, per sibling sample | same class; not reported in miles | 3 |
| [003](003-skyrl-kl-loss-stepwise.md) | SkyRL | step-wise KL loss is a mean over step rows | extension of SkyRL#1278 | 3 |
| [004](004-slime-fully-masked-rows.md) | slime | fully masked rows: phantom token, REINFORCE++ crash | KNOWN slime#2560 (+ trigger note) | 2 |
| [005](005-verl-drgrpo-divisor.md) | verl | Dr.GRPO divisor = micro-batch width | KNOWN verl#9130 | 2 |
| [006](006-slime-dp-schedule-silent-drop.md) | slime | non-dividing global batch silently drops rollouts | low severity; H9 length bias not supported | 2-3 |
| [007](007-nemo-rl-float32-group-std.md) | NeMo RL | GRPO group std via one-pass float32 formula: rounding-dominated (sometimes 0) for near-equal groups | low severity; class known (NeMo RL #4158, #5092), residual near-equal case; found by a negative control | 2 |
| [008](008-verl-multitraj-rs-final-output.md) | verl (V1) | multi-output GRPO: sequence-level rollout RS on a session's final output zeroes the PG credit of its other outputs (argmax on the RS-modified mask) | live at main; **rediscovery: publicly identified first by a CodeRabbit review comment on verl PR #8754 (2026-12-15T02:05Z, ~14.5 h before our write-up); fixed in that open PR (0d0c17b1, 2026-12-16)**; found by targeted code reading, not by the harness; our repro passes on the fix; not filed (would be a duplicate); argmax mechanism earlier noted in a fork PR (Jackie2049/verl#7); impact not established | 2 |
| [009](009-arlarena-gspo-per-turn-ratio.md) | ARLArena (vendored verl) | published "sequence-level" GSPO comparison: WebShop/ALFWorld scripts store one row per step, so the ratio is per turn; the math/TIR pipeline stores one row per episode, so there it is episode-level | design observation, not a bug; consistent with the paper's stated segmentation; not known whether this commit produced the reported runs or whether the ranking depends on it; Draft 6 unsent | 3 |

Documented or intended behaviour the harness also found (positive controls; no finding):
- TRL bnpo uses a per-micro-batch token mean (grpo_config.py:255-257).
- NeMo RL's leave-one-out std mixes scales (docs/guides/grpo.md:821-833; fix: `full_group_std`).
- prime-rl drops solved-all groups when rewards exceed 1 (docs/algorithms.md:378).
- verl's singleton-group fallback is intentional.
- slime's group-0 reward fallback is intentional (custom flat generators only).

Evidence levels: 1 harness cell only, 2 minimal repro on real code, 3 traced to file:line with
the intended objective stated, 4 measured on a real model, 5 effect on learning,
6 maintainer-confirmed. Nothing here is at 4 or above. The E1 toy learning effect supports 001
in a toy model only.

Nothing has been filed, posted or sent. Every "draft" above is text for you to review.
