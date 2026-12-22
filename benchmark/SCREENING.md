# Benchmark screening record

The selection rule is in `BET.md`, "Benchmark selection rule (declared now)". This file
records every candidate that was screened and what was decided.

## Deviation from the declared screening order (disclose in any write-up)

BET.md says: the named bugs first, then each framework in a fixed order, newest first. What
actually happened:
- Screening went **round-robin across frameworks**.
- Within that, I **built quick-to-extract bugs first**.
- Candidates were skimmed from `git log --grep` output and fix titles before the regex pool
  was worked through in order.

This is a selection bias towards bugs whose changed code is self-contained, which is also
the kind a function-level differential tester is most likely to catch. Treat the detection
rate as an upper bound for "bugs in self-contained loss/advantage code". It is not an
estimate over all RL post-training gradient bugs.

## Included and built (8)

| id | fix | class known at design? | reference objective |
|---|---|---|---|
| slime-2457 | THUDM/slime#2457 | no | pre-freeze |
| transformers-ga | transformers 4.45.2 → 4.46.0 | yes (motivated R12) | post hoc (`nll`) |
| slime-2247 | THUDM/slime#2247 (78156c53) | no | pre-freeze (`dual_clip`) |
| skyrl-1353 | SkyRL #1353 | no | pre-freeze (k3 KL) |
| skyrl-1507 | SkyRL #1507 | no | pre-freeze |
| prime-2562 | prime-rl #2562 | no | post hoc (`dppo_binary`, `logratio_sq`) |
| openrlhf-gspo | OpenRLHF 1b23ecf | yes (aggregation class) | pre-freeze (`gspo_seq`) |
| verl-5366 | volcengine/verl#5366 (3671d37f) | yes (DP aggregation class) | pre-freeze (`token_sum`, `scale`) |

## Qualifying but not built: counted as misses by construction (2)

| id | why it qualifies | why the method cannot see it |
|---|---|---|
| NeMo RL #3882 (724344ffb, "group advantages by rollout identity") | Pre-fix, GRPO groups are keyed by prompt content. Two distinct groups whose prompts are identical, or rewritten by the rollout, are merged into one baseline, which changes every advantage in them. On the gradient path; objective stated by the fix. | The generator gives every group a distinct identity. No trial ever has two groups with the same prompt, and no relation varies prompt content. |
| TRL #6024 ("`num_items_in_batch` spans the generation batch") | When `steps_per_generation` ≠ GA, the token divisor covers the whole generation batch, not one accumulation window. That rescales every optimizer step's gradient. | Within one optimizer step the effect is a pure positive rescaling, which the frozen method records as `scale`, not as a detection (as with verl-5366). Not built, so this is expected, not measured. |

## Excluded

| candidate | reason |
|---|---|
| slime #2235 | Only under context parallelism (CP). CP is not emulated; criterion 3 (CPU-runnable at both commits) fails without a CP emulation. |
| slime #2114 | Logging only (criterion 1). |
| verl #4711 | Metrics only (criterion 1). |
| verl #9007 | Rejection sampling with a whole batch fully masked. Out of the generator's domain (every trial has at least one live token). |
| verl #6957 | Critic / value loss: not on the policy-gradient path the relations cover. |
| TRL #6648 | Entropy bonus/metric: not on the declared objective path. |

## Listed, not screened (time)

- slime: #1372, #365, #987/#990, 2b10784d
- verl: #5417, #6348, #7225
- TRL: #4454 (GFPO), #6439
- prime-rl: #4465, #2034, #1188, #1074, #583, #517, #390
- SkyRL: #1296, #462, #1635
- NeMo RL: #5216, #4367, #4487
- OpenRLHF: #1383, #1434, #1335, #1250, df78645 / 3a9815c (token loss aggregation), 9673a87

These are the next held-out set. Rules v4 (`benchmark/common.py::calibrate`) was written
after all 8 built bugs had been read, so **only bugs from this list can validate v4**.
