# 006: slime, a non-dividing `--global-batch-size` silently drops trailing rollouts (lead H9)

**Status:** low severity, a config-validation gap. The drop itself is documented in the
`build_dp_schedule` docstring and intended. H9's length-bias hypothesis is **not supported**.
**Evidence level:** 2 (real function), with argument validation at level 3 (code reading).
**Pinned:** slime `8ec3d9ed`.

## Claim
`build_dp_schedule` (`slime/utils/dp_schedule.py:135-147`) trains
`num_rollouts // global_batch_size` steps, and rollouts past that are not scheduled. On the
default path the rollout count is fixed: `sglang_rollout.py:589` asserts `rollout_batch_size`
groups. So a drop happens only when `--global-batch-size` is set directly and does not divide
`rollout_batch_size * n_samples_per_prompt`. `arguments.py:2174-2181` validates
`global_batch_size` only together with `--num-steps-per-rollout`. Nothing is logged.

## Objective
Train on every rollout that was generated. This is aggregate: whole rollouts disappear from
the step.

## Repro
```
.venv/bin/python repro/slime_dp_schedule_drop.py
```
```
slime @ 8ec3d9ed  slime/utils/dp_schedule.py
rollouts: 10, global_batch_size: 4 -> steps: 2
trained rollouts: [0, 1, 2, 3, 4, 5, 6, 7]
dropped rollouts: [8, 9]  (prompt 4, both samples)
log records emitted while scheduling: 0
```

## H9 answers
- **Do counts vary in practice?** Not on the default path, which asserts a fixed count. They
  would vary with custom rollout functions, or with proposals such as open PR #1901 (filter
  zero-advantage samples) and #378 (ragged rollouts). In those cases this drop would bite every
  step without any message.
- **Are the dropped rollouts the longest?** No. Groups are sorted by dataset index before
  training (`rollout/base_types.py:57`), so the dropped rollouts are the highest-index prompts,
  not the slowest or longest generations.

## Prior art
PR #2065 (open) drops trailing rollouts in another edge case, so dropping is a deliberate
design. No issue asks for a divisibility check. Searches: "global_batch_size divisible",
"trailing rollouts dropped", "dp_schedule drop", "samples dropped global batch".

## Draft (one-line suggestion; not filed)
> When `--global-batch-size` is given without `--num-steps-per-rollout`, consider asserting (or
> warning) that `rollout_batch_size * n_samples_per_prompt % global_batch_size == 0`.
> Otherwise the remainder is dropped from every rollout step without a log line
> (`dp_schedule.py:135`).
