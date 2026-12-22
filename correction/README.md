# Correction: episode-level GSPO ratio for episodes stored as several rows

**Problem.**
- verl, slime, SkyRL, TRL and NeMo RL compute GSPO's sequence ratio once per stored row.
- When an agent episode is stored as several rows, each row gets its own ratio and its own
  clip decision. Examples: step-wise multi-turn training, compaction segments, and chunking
  for length.
- Off-policy, the gradient then depends on the storage rather than on the declared
  objective. On-policy it does not (THEORY.md Prop. 3).
- A *multiplicative* detached per-row weight cannot undo a clip decision (THEORY.md
  Remark 4). Something episode-level has to cross row boundaries: either the ratio
  statistic itself, or a shift of the old log-probs.

**Fix (this patch).**
1. Each row contributes three detached scalars to its episode: the masked sum of
   log-ratios, the token count and 1, its row count.
2. These are summed per episode in float64, with an optional all-reduce across
   data-parallel ranks.
3. The episode mean replaces the per-row mean inside verl's existing GSPO-token
   construction (THEORY.md Prop. 5).

Under `token-mean` aggregation the gradient then equals that of the episode stored as one
row, up to floating-point rounding of the statistic.

**Alternative without touching the loss function (THEORY.md Remark 4).**
- Shift each row's old log-probs by (row mean log-ratio − episode mean log-ratio),
  detached. The *unchanged* per-row GSPO then sees the episode ratio and makes the episode's
  clip decision.
- This is tested through verl's real `ppo_loss` with the default `row` unit, and in
  `minimal_repro.py`.
- It needs the same episode statistic at the current parameters, so the same co-location
  or extra-forward requirement applies.
- Everything else that reads `old_log_probs` must still see the unshifted values: logged
  KL and clip-fraction metrics, and decoupled-mode rollout IS (π_old/π_rollout).

**Patch.** `verl-6e278ed7-gspo-episode-ratio.patch`, against verl at the pinned commit
`6e278ed7`: +159/−4 lines over five files (`git apply --numstat`).
- `verl/trainer/ppo/core_algos.py`:
  - an opt-in argument `episode_log_ratio=None` on `compute_policy_loss_gspo`;
  - a helper `compute_episode_log_ratio(log_prob, old_log_prob, response_mask,
    episode_index, num_episodes=None, process_group=None, expected_num_rows=None)`.
  - The helper upcasts before subtracting.
  - With `process_group` it requires `num_episodes`, and therefore global ids.
  - It all-reduces a row-count channel. If `expected_num_rows` is given, it raises when
    rows of an episode are missing from the call, whether split across micro-batches or
    ranks.
- `verl/workers/config/actor.py`: `PolicyLossConfig.gspo_ratio_unit: str = "row"`.
- `verl/workers/utils/losses.py::ppo_loss`, verl's per-micro-batch loss entry point for the
  engine workers:
  - with `gspo_ratio_unit: episode`, it computes the statistic from the micro-batch's own
    current-forward log-probs (co-location mode);
  - it **raises** when an episode's rows are split across micro-batches, when
    `loss_agg_mode` is not `token-mean`, or when `rollout_is_weights` are present.

The default path is bitwise unchanged, and a test checks that.

**Tests: 121, all passing** (`test_output.txt`, both file orders):
```bash
./scripts/setup.sh
```
```bash
./scripts/setup_correction.sh
```
```bash
.venv/bin/python -m pytest -q -s correction/
```

`test_verl_episode_ratio.py` (73 tests) calls verl's real loss function with a real
`ActorConfig`:
- **The defect, documented:** without the fix, the 3-token counterexample's partitions
  disagree with the whole episode.
- **With the fix:**
  - the counterexample and 40 random episodes match the unsplit episode under random
    partitions, both advantage signs, rtol 1e-12, float64.
  - **Coverage is asserted, not assumed:** 19/40 of the random cases have a row whose clip
    status differs from the episode's, and 5/40 have the episode itself clipped. The test
    requires at least 10 and 3.
  - 20 float32 random cases match at rtol 1e-6. Cases within 1e-6 of a clip boundary are
    skipped by rule; none were skipped in this run.
  - float32 single-row statistic vs the default per-row mean: bitwise equal in 200/200
    cases in this run.
  - Masked (rejected) tokens are excluded (cf. verl #8636), and episodes do not mix.
- **Data parallel, 2 gloo ranks with the real `torch.distributed.all_reduce`:**
  - rows of one episode combine across ranks;
  - a missing row raises on every rank holding that episode;
  - `process_group` without `num_episodes` raises.
- **Default behaviour is bitwise identical** to the unpatched function, for `token-mean`
  and `seq-mean-token-mean` (hex floats of the loss and every gradient entry).

`test_verl_ppo_loss_integration.py` (48 tests) goes through verl's real `ppo_loss`. Inputs
are built the way verl's own CPU test builds them (`left_right_2_no_padding`, jagged model
log-probs). It covers:
- the defect without the option;
- split storage equal to the joined episode with the option: 5 partitions × 2 advantage
  signs and 12 random 3-episode batches, float64 rtol 1e-12;
- 8 random float32 batches with the trainer's global token-count normalisation
  (`batch_num_tokens` set), rtol 1e-6;
- the old-log-prob-shift route with the default `row` unit (5 partitions × 2 signs);
- raises:
  - rows split across micro-batches;
  - missing fields;
  - `seq-mean-token-mean`, `seq-mean-token-sum`, `seq-mean-token-sum-norm`;
  - `rollout_is_weights` present;
- a bitwise-unchanged default.

**What the patch does not do (stated limits):**
- **Episode ids are produced; the trainer is still not runnable end to end here.**
  - *Producer (added 2026-12-18).* `episode_ids_from_trajectory_keys` in
    `verl/trainer/ppo/v1/utils.py` maps V1 TransferQueue keys `{uid}_{session_id}_{index}`
    to one id per agent-loop session and that session's row count.
  - `_compute_advantage` in `trainer_base.py` writes `episode_index` and `episode_num_rows`
    to TransferQueue with the advantages, only when `loss_mode='gspo'` and
    `gspo_ratio_unit='episode'`.
  - `test_verl_episode_ids.py` (6 passed; output in `test_episode_ids_output.txt`) checks the
    path keys → ids → verl's `compute_episode_log_ratio` over shuffled turn rows → each
    joined episode's mean log-ratio, to 1e-12 in fp64. It also checks that a missing row of a
    multi-row episode raises.
  - The producer is compiled from its exact source, because the `verl.trainer.ppo.v1`
    package calls `ray.remote` on import.
  - *Remaining limitation, precisely.*
    1. Not verified: that the actor worker's `train_mini_batch` fetches the two new fields
       from TransferQueue. The worker-side fetch path was not traced.
    2. The mini-batch split is by rows (`ppo_mini_batch_size × rollout.n`, optionally
       shuffled), so one episode's rows can land in different optimizer steps.
    3. The micro-batch split, with or without dynamic batch sizing, can separate rows
       within a step.
    - In cases 2 and 3 the option raises (row-count check) rather than computing a wrong
      ratio. Making it run needs either a session-aware split (keep each session's rows in
      one micro-batch) or the extra-forward mode below.
  - None of this runs inside the distributed trainer, which this machine cannot run.
  - **Our own trainer** (E8, `experiments/e8_online/e8_online.py`) is end to end on one
    process: rollout-time episode ids → turn rows → the correction. Every minibatch there
    holds complete episodes, and the episode statistic is also recomputed by verl's
    function from the stored ids and compared.
- **There is no extra-forward mode.** When episodes cannot be co-located (rows split
  because the episode does not fit), the statistic needs one no-grad forward over the
  mini-batch at the current parameters, then the all-reduce. The all-reduce and its
  row-count check exist and are tested with 2 gloo ranks; the extra forward is not wired.
  - The collective must be called in lockstep on all ranks.
  - The statistic from a no-grad forward is exact only if that forward is numerically
    identical to the training forward. At GSPO's ε, bf16 differences can flip a clip
    decision.
- **It fixes the ratio unit, not the linear weighting.** `seq-mean-*` modes weight every
  stored row as a sequence, which is the known issue verl PR #7580's `loss_weight`
  addresses. The option refuses these modes rather than doing half the job.
- **Sequence-level rollout IS/RS is still per row.** These weights are detached, so
  per-episode IS/RS broadcast to rows would fix them exactly (THEORY.md §2). That is not
  implemented: the option refuses `rollout_is_weights`. Sequence-level *rejection* applied
  upstream to `response_mask` cannot be detected here and remains per row.
- **It is not a claim that the episode unit is better.** It makes the unit a declared
  choice rather than a side effect of storage. Segment-level ratios (HISPO, GSsPO,
  CM-GSPO) remain valid, *declared* alternatives.
- **Not submitted upstream.**
