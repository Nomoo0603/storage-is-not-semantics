# 007: NeMo RL, GRPO group std from the one-pass formula in float32: rounding-dominated, sometimes exactly 0, for near-equal groups

**Status:** low severity, a known class (NeMo RL #4158, #5092) with a residual case that is
not covered. Draft. **Not filed, nobody contacted.**
**Evidence level:** 2 (the real function at the pinned commit, called directly). Training
impact: **not established**.
**Pinned:** NeMo RL `ecdd593015841fa0d46656b0ccd1d17ba6abf48b` (frameworks.lock).
**How it was found:** the negative-control run of the differential search
(`benchmark/controls.py`, LOG.md entry 13). R10 (reward shift) failed on a group with
rewards [1.326, 1.371]. That is a flag on code believed correct, traced to the code.

## Claim
`calculate_baseline_and_std_per_prompt` (`nemo_rl/algorithms/utils.py:235-242`) computes

    std = sqrt((E[r^2] - E[r]^2) * n / (n - 1))

over each prompt group (leave-one-out or not), on float32 rewards. The trainer builds
rewards with `torch.tensor(list_of_python_floats)` (`nemo_rl/experience/rollouts.py:1071,
1620, 3643`), and `rollout_reassembler.py:1452` sets `dtype=torch.float32` explicitly.

When a group's spread s is small relative to its mean m, the subtraction cancels. The
relative std error grows roughly like 1.2e-7 · (m/s)^2. If the difference comes out
negative, `sqrt` gives NaN and `.nan_to_num(0)` gives std = 0. The advantage code then skips
normalisation for that row (`advantage_estimator.py:199`,
`normalize_mask = (std > 0) & ~is_trivial_distribution`). That row is left on the raw reward
scale while its peers are normalised.

## Objective
The documented GRPO advantage, (r − baseline) / (std + 1e-6), with std the sample std of the
group (leave-one-out by default), as documented in `docs/guides/grpo.md` (section added by
#4158). This is per-sample: individual advantages are wrong, not an aggregate.

## Prior art (closest first)
- **NeMo RL #4158** (`8535caefc`, 2026-09-21) documents this exact mechanism: "The `std`
  division is manually skipped to avoid dividing by FP32 rounding errors from computing the
  difference between the square of the mean and the mean of the square". It skips only
  groups whose rewards are **exactly** equal, and states: "Small `std` that is not a
  consequence of rounding errors will not be skipped".
- **NeMo RL #5092** (`3a276d5aa`, 2026-12-01) adds opt-in `full_group_std`, which uses the
  two-pass `Tensor.std`. It is only valid with the leave-one-out baseline and is off by
  default.
- The numerical-analysis fact is textbook: one-pass variance is unstable; two-pass or
  Welford is stable (e.g. Chan, Golub & LeVeque 1983).

So the class is known to the maintainers. What is new is a measurement: for near-equal, not
exactly equal, groups, std on the default path is dominated by rounding, and sometimes 0.

## Repro (exact command, raw output)
```
cd /home/user/unitprobe
.venv/bin/python experiments/nemo_std/measure.py > experiments/nemo_std/raw.txt
```
The script calls the real function, unchanged source, on float32 rewards
m + s·N(0,1). There are 2000 groups per cell, seed 0. Truth is the float64 two-pass std of
the same float32 values, so only the formula's arithmetic is measured. Excerpt from
`raw.txt` (G = 8, no leave-one-out; leave-one-out and G = 16 are similar):

| mean m | spread s | s/m | median rel. err | p99 rel. err | std == 0 |
|---|---|---|---|---|---|
| 0.5 | 1e-1 | 2e-1 | 9.7e-07 | 8.6e-06 | 0.000 |
| 3.0 | 3e-2 | 1e-2 | 3.8e-04 | 3.3e-03 | 0.000 |
| 3.0 | 1e-2 | 3.3e-3 | 3.5e-03 | 2.9e-02 | 0.000 |
| 3.0 | 3e-3 | 1e-3 | 3.8e-02 | 3.2e-01 | 0.003 |
| 3.0 | 1e-3 | 3.3e-4 | 4.4e-01 | 1.55 | 0.304 |
| 10.0 | 3e-3 | 3e-4 | 6.3e-01 | 1.64 | 0.356 |
| 10.0 | 1e-3 | 1e-4 | 1.00 | 6.17 | 0.634 |

## Who is affected, honestly
- **0/1 (verifiable) rewards: nobody.** A group is either exactly equal, which is handled,
  or has spread ≥ ~0.35 at m ≤ 1.
- **Continuous rewards with an offset** (reward-model scores, shaped rewards) where a
  group's responses score nearly the same, below s/|m| ≈ 1e-3: std is wrong by tens of
  percent and is sometimes 0. A typical case is late in training when a group collapses
  to near-duplicates.
- Whether this changes training is **not established**. Std-normalising near-equal groups
  already amplifies noise; this error sometimes damps that, sometimes not.
- Fix options, none tested upstream: subtract the baseline before squaring (two-pass), or
  compute in float64. Both are cheap.

## Counterargument
The case the maintainers cared about, exactly equal rewards giving explosive advantages, is
handled. The near-equal regime may be rare in practice, and the effect may be benign.
An engineer could reasonably call this "working as intended within float32".

## Falsification
- If NeMo's trainer were shown to build rewards in float64 on the default path, the effect
  shrinks by ~1e-9 and the finding dies. I found only float32 constructions.
- If continuous-reward recipes never produce groups with s/|m| < 1e-3, it is moot. Not
  measured: no access to real RM reward logs.

## Related pattern in slime (measured 2026-12-15; known upstream)
slime `utils/distributed_utils.py:138-158` (`distributed_masked_whiten`, at 8ec3d9ed,
2026-12-04) whitens advantages with the same one-pass float32 variance, and does not clamp
before `rsqrt`. It is called from `backends/megatron_utils/loss.py:891` when
`--normalize-advantages` is set, which slime requires for `reinforce_plus_plus`.

- **How it surfaced:** the held-out benchmark's shrinker walked onto it while shrinking
  slime #1372 (benchmark/HELDOUT.md, "Shrink validity"). A batch of 2 one-token episodes
  with equal rewards produced a `ref` failure at both commits; seed 2 gave NaN.
- **Measured** with the real function extracted at 8ec3d9ed, on CPU, torch 2.15.0.
  Command:
  `python experiments/slime_whiten/measure.py /home/user/fw/slime`.
  Raw output: `experiments/slime_whiten/raw.txt`.
  - **Near-equal inputs:** 200 trials per cell; the error is relative to the float64
    two-pass truth.
    - At spread/mean 1e-2, median error about 4e-4.
    - At 1e-3, median about 4e-2 and p99 up to 0.19.
    - At 3e-4, 12-15% of trials are NaN; at 1e-4, 30-33% are NaN.
    - The pattern is the same at n = 64, 1024 and 16384.
  - **Exactly constant inputs:** c = 0.7 at n = 4096 and n = 16384 gives **every output
    NaN**. The computed variance is negative by more than the 1e-8 epsilon.
    - c in {0.1, 0.3} gives small nonzero outputs (about 1e-4) where exact whitening gives 0.
    - c in {0.25, 1.0}, which are dyadic, gives exactly 0.
    - **Caveat:** CPU reduction order. GPU summation differs, so the (c, n) pairs that
      trigger will differ. The mechanism does not.
- **Reachability**, argued from the call path, not shown in a training run:
  - It needs `--normalize-advantages` with advantages that are near-constant and non-zero
    across the whole global batch.
  - Example: REINFORCE++ returns when every sample in the global batch gets the same
    non-dyadic reward, with kl_coef 0 or short responses.
  - Group-baselined estimators (GRPO) produce near-zero means and are not at risk.
- **Prior art, which settles novelty:** **slime PR #2526** ("fix(ppo): stabilize
  distributed advantage whitening", opened 2026-11-09, open and unmerged at 8ec3d9ed)
  describes this exact mechanism, gives a NaN reproducer and proposes a float64 two-pass
  fix. Separately, issue #1369 (open) is about `shift_mean=False` semantics, not precision.
  **This is not a new finding.** The measurement here independently corroborates #2526 and
  adds the constant-input case and the error curve. If anything is ever sent, it would be a
  supporting comment on #2526, drafted only with the user's approval.

## Draft note (only if the user decides to send it; not sent)
> NeMo RL #4158 skips std normalisation for exactly-equal groups because the one-pass std
> (`E[r^2] - E[r]^2`, float32) is rounding noise there. The same cancellation applies to
> near-equal groups. Calling `calculate_baseline_and_std_per_prompt` @ecdd5930 directly on
> float32 rewards m + s·N(0,1), G = 8: at s/m = 1e-3 the median std error is ~4% (p99
> ~30%); at s/m = 3e-4 ~30% of groups get std = 0 and are left unnormalised. A two-pass
> std (subtract the baseline first) or float64 removes it. Repro script attached.
> Happy to be told this regime does not occur in your recipes.
