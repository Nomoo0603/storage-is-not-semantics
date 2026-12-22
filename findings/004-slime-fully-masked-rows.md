# 004: slime, fully masked rows: phantom-token normaliser and a REINFORCE++ crash (KNOWN)

**Status:** KNOWN and credited. slime#2560 (open, 2026-11-25, morluto) covers both effects with a
CPU repro. Open fix PRs: #2562, #2563, #2570, #2603. The harness found it independently, so this
is a positive control. One possible addition: a second trigger that uses only built-in flags.
**Evidence level:** 2 (harness cells on the real path). The partial-rollout trigger is level 3
(code reading).
**Pinned:** slime `8ec3d9ed`.

## What the harness saw
- **grpo, cispo, gspo, ... R03 `sss` (k = 0.75):** appending a fully masked group rescales the
  gradient. Fully masked rows count in the per-rollout mean.
- **grpo-tokenloss R03 (k = 0.942) and R16 (k = 0.974):** `clamp_min(loss_mask.sum(), 1)` adds one
  phantom token per fully masked row or segment.
- **reinforce++ R03 and R16 `EEE`:** `AssertionError: Sequence at index N is fully masked`
  (`slime/utils/ppo_utils.py:587`).

Objective: an objective defined over real tokens and samples only (R03). It is token-weighted
for `--calculate-per-token-loss` and rollout-weighted otherwise. The R03 rescaling is exact and
aggregate: direction is kept and only the scale changes. The crash is categorical.

## Possible addition to #2560 (draft comment; not posted)
> A second trigger that needs no custom filter: `--partial-rollout
> --mask-offpolicy-in-partial-rollout`. `abort()` (`slime/rollout/sglang_rollout.py:472-482`)
> returns a whole group to the buffer if any member was ABORTED with a partial response. On the
> next rollout, `generate_and_rm` sets `loss_mask = [0] * response_length` (lines 296-297) and
> then returns early for the group's COMPLETED/TRUNCATED members (lines 300-304). So the finished
> siblings of an aborted sample come back fully masked, which meets the
> `reinforce_plus_plus` assertion and the normaliser path described here.

Caveat: this is code reading only. Neither flag combination was run end to end (no GPU or
sglang here).

## Prior art
- Searches: "fully masked", "remove_sample reinforce", "reinforce_plus_plus assert",
  "reinforce++ partial rollout", "get_reinforce_plus_plus_returns" (is:issue and
  is:pull-request).
- #2560 is the match. Credit goes there.
