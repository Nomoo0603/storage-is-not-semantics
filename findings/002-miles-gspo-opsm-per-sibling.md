# 002: miles has the same pattern: GSPO's ratio and OPSM's KL are per sibling sample

**Status:** the baseline class (001) reproduced in a second framework (miles began as a fork of
slime). It is not reported in miles. Not filed.
**Evidence level:** 3. There is a minimal repro on the real functions, traced to file:line, and
the intended objective is taken from miles's own comments. There is no full-path harness cell:
no miles adapter was built (see history/NEXT.md).
**Pinned:** miles `6a304fee`.

## Claim
In v2 agentic sessions, one rollout can return several samples that share one `rollout_id`
(`miles/rollout/generate_hub/agentic_tool_call.py:174-179`). miles treats the rollout as the
unit on two of its three paths:
- **Rewards:** "Normalize one shared reward per rollout, then broadcast it to siblings"
  (`miles/ray/rollout/train_data_conversion.py:334-344`).
- **Loss denominators:** "every sibling of one rollout carries the sum over all of that
  rollout's samples, so the loss reducer reconstructs one token-weighted mean per rollout"
  (`train_data_conversion.py:324-331`).
- **But per sample:** `compute_gspo_kl` and `compute_opsm_mask`
  (`miles/backends/training_utils/loss/hub/math_utils.py:184-251`) are called per sample
  (`.../loss/hub/losses.py:158-199`, calls at 182 and 194).

## Objective
The episode-level objective in miles's own comments: one shared reward and one token-weighted
mean per rollout. The comparison is exact and per-token, as in 001.

## Repro
```
.venv/bin/python repro/miles_gspo_opsm_siblings.py
```
```
miles @ 6a304fee  miles/backends/training_utils/loss/hub/math_utils.py
one sample   [6]    GSPO ratio per token [0.8187, 0.8187, 0.8187, 0.8187, 0.8187, 0.8187]   OPSM keep (delta=0.3, A<0) [1, 1, 1, 1, 1, 1]
two siblings [3,3]  GSPO ratio per token [1.0, 1.0, 1.0, 0.6703, 0.6703, 0.6703]   OPSM keep (delta=0.3, A<0) [1, 1, 1, 0, 0, 0]
```

## Prior art (radixark/miles; search API, is:issue and is:pull-request)
- **Round 1:** "gspo compact", "gspo rollout_mask_sums", "opsm sibling", "gspo multi-turn
  segment", "gspo", "opsm", "sequence-level importance".
- **Round 2:** "gspo agentic", "opsm rollout", "gspo sibling", "gspo v2 samples",
  "gspo multi-turn", "opsm multi-turn", "sequence ratio segment".
- **Result:** nothing on GSPO or OPSM per sibling.
- **Closest:**
  - #2378 (open): reward normalisation overweights multi-trajectory rollouts. This is the reward
    side, and the per-rollout normalisation at the pinned commit already addresses it.
  - PR #1927: loss-side `rollout_mask_sums`.
  - PR #1325: count each rollout once under fan-out.

## Draft upstream issue (draft only; not filed)
> **GSPO ratio and OPSM mask are per sample, while rewards and loss weights are per rollout**
>
> When a v2 agentic session returns several samples with one `rollout_id`, miles normalises one
> reward per rollout and reconstructs one token-weighted mean per rollout (`rollout_mask_sums`).
> `compute_gspo_kl` and `compute_opsm_mask` (`loss/hub/math_utils.py:184-251`) still average
> the log-ratio per sample. Repro on those two functions: 6 tokens, new log-probs
> `[0,0,0,-0.4,-0.4,-0.4]` against old 0.
> - One sample: ratio 0.8187 everywhere; OPSM (delta 0.3, A < 0) keeps every token.
> - Two siblings: ratio 1.0 / 0.6703; OPSM masks one sibling.
>
> On-policy, the gradient is the same either way, so on-policy tests cannot see this. Is the
> sibling meant to be the GSPO "sequence"? If not, the mean log-ratio could be reduced per
> `rollout_id`, the same way `rollout_mask_sums` is. The same class is tracked in SkyRL#1278.

## Teach-back (short; the full version is in 001)
- **Concrete:** a sibling with a single drifting turn gets its own ratio, so its clip and mask
  decisions are made without the rest of the rollout.
- **Formal:** see 001. Siblings play the role of segments.
- **Skeptic Q:**
  - *"miles fixed the reward side, so isn't this solved?"* No. The reward side (#2378) and the
    loss denominators are fixed. The ratio unit is a third place where the unit appears, and it
    still uses the sample.
  - *"Is the v2 multi-sample path common?"* It happens when the agent's turns cannot be merged
    into one token sequence (re-rendered history). How often that happens in practice is
    unmeasured.
  - *"Why no full-path cell?"* No miles adapter was built in this session, so the evidence is
    the two functions plus code reading of the call site.
- **For you:** write the miles adapter by copying the slime one, then check that R15-R18 for
  gspo/opsm come out `.XX`. That would turn this into a full-path cell.
