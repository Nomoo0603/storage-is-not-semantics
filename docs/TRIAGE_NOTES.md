# Triage notes (working log, appended as adapters land)

Working log.  The reviewed write-ups are in findings/ (index: findings/README.md); where this
log and a finding disagree, the finding is newer.

Evidence levels (from the brief): 1 = harness cell only, 2 = minimal repro on real code,
3 = traced to file:line with the intended objective stated, 4 = measured effect on a real
model, 5 = effect on learning, 6 = maintainer-confirmed.  Nothing here is above 3 unless stated.

## slime @ 8ec3d9ed
- GSPO / OPSM per-segment ratio & KL (baseline result; known class: SkyRL#1278, yeto#602).
- REINFORCE++ AssertionError "Sequence at index N is fully masked" on any fully-masked sample
  (R03, R16): slime/utils/ppo_utils.py:587 in get_reinforce_plus_plus_returns.
  KNOWN: slime#2560 (open, 2026-11-25, morluto) "Fully masked rows (remove_sample=True) bias
  per-token loss and abort REINFORCE++" -- covers both this crash and the clamp_min phantom
  token below, with a CPU repro.  Fix PRs open: #2562 (normaliser), #2563 (REINFORCE++ zero
  returns), #2570 (per-rollout mean), #2603 (both).  Searches: "fully masked", "remove_sample
  reinforce", "reinforce_plus_plus assert", "reinforce++ partial rollout",
  "get_reinforce_plus_plus_returns" (is:issue and is:pull-request).
  Possible addition to #2560 (evidence level 3, code reading only): a second, built-in trigger.
  With --partial-rollout --mask-offpolicy-in-partial-rollout, abort() (sglang_rollout.py:472-482)
  returns a whole group to the buffer if any member was ABORTED with a partial response; the
  group's COMPLETED/TRUNCATED members come back through generate_and_rm, which first sets
  loss_mask=[0]*response_length (line 296-297) and then returns early (line 300-304).  So the
  completed siblings of an aborted sample train fully masked.  Masking them is consistent with
  the flag's intent (their tokens are off-policy); the consequences are #2560's (crash under
  reinforce_plus_plus, phantom-token / denominator dilution).  Draft: a comment on #2560, not a
  new issue.
- R03 scale k=0.75: fully-masked rollouts counted in step_global_batch_size (direction kept).
- calculate_per_token_loss: clamp_min(mask.sum(),1) phantom token on fully-masked row/segment
  (scale).  KNOWN: slime#2560 path 1; fix PR #2562.
- R03 k=0.75 (fully-masked rollouts counted in the per-rollout mean): KNOWN, PR #2570.
- dp_schedule.py drops trailing rollouts (documented in docstring) -> H9.
- batch_builder.py:236-241 reward-normalisation fallback: with no group_index on any sample and
  a batch that is not exactly n_samples_per_prompt*rollout_batch_size rollouts, every rollout
  goes into group 0 (batch-level baseline), silently.  The default data_source sets group_index
  (data_source.py:126), so only custom flat generators reach it.  Commented as intentional
  ("Preserve the positional convention for older flat generators").  Not a finding; at most a
  warning suggestion.

## verl @ 6e278ed7
- seq-mean-token-sum-norm without loss_scale_factor: per-micro-batch `loss_mask.shape[-1]`
  -> direction change under micro-batching/DP (R12/R13/R14/R16, k=1.39, err 0.67).
  Docstring says "If None, uses loss_mask.shape[-1]. Set this to a constant value to ensure
  consistent normalization" -> documented-ish.
  KNOWN: verl-project/verl#9130 (open PR, 2026-12-08, xinxuxin) "use response_length as default
  Dr.GRPO scale factor in V1 losses" -- same mechanism (V1 jagged tensors padded per
  micro-batch, so the divisor depends on micro-batch composition), same toy shape (lengths 2
  and 8: -0.0625 vs -0.25).  Older: #3741 (open issue, 2025-10-13).  Related: #9184 (seq-mean
  valid-sequence count across DP), #9149 (0/0 on fully masked batches), #4721 (grad-accum tests).
  -> positive control #3: the harness independently found the bug an open PR fixes.
  (Repo moved: volcengine/verl -> verl-project/verl; search the new name.)
- seq-mean modes / gspo on split rows: verl has no native multi-row episode -> non-native.
- GRPO singleton group -> mean 0, std 1 (raw score as advantage): explicit branch
  core_algos.py:314-316 -> intended fallback (REINFORCE without baseline for n=1), not a
  finding.  Neighbour: #7793 (RLOO scalar vs vectorized disagree on singleton groups).

## TRL @ a7eb9226
- bnpo: per-micro-batch token mean, documented (grpo_config.py:255-257) -> positive control.
- R09/R11 approximate: eps=1e-4 in std denominator (err ~4.5e-5) -> tolerance, not a bug.

## SkyRL @ 22151940 (step-wise path = native multi-row)
- token_mean, prompt_mean (default), cispo, rloo, dppo: pass all 18 relations at all 3 points,
  including split/DP/micro-batch -> negative result (good engineering: step-level
  MinibatchLossNormalization folded into advantages, worker x dp_size).
- sequence_mean (grpo, gspo) R15-R18 fail on-policy err 0.72; seq_mean_token_sum_norm R15-R18
  scale-only: num_sequences counts step rows.  KNOWN: SkyRL#1278 (open, 2026-03-05) lists
  sequence_mean and seq_mean_token_sum_norm; draft PR #1432 (open) would reject them in
  step-wise mode; not rejected at the pinned commit (utils.py:685-703 only rejects gae,
  reinforce++, token_mean_legacy).
- gspo/token_mean R15-R18: pass on-policy, fail off-policy (per-step sequence ratio).
  KNOWN: SkyRL#1278 first bullet.
- KL loss (use_kl_loss=True, the default, k3, coef 0.001): worker.py RL branch always reduces
  KL as `sequence_mean_contribution(masked_mean(kl, loss_mask, dim=-1))` over *rows*, regardless
  of loss_reduction.  Step-wise -> per-step mean, so default config (prompt_mean + KL) fails
  R15-R18 on-policy (err 1.6e-4 at coef 0.001; 4.3e-3 at coef 0.05).
  NOT listed in #1278 (lists use_kl_in_reward as incompatible, not use_kl_loss) nor in #1432's
  guardrails.  Same class as #1278's sequence_mean bullet -> report as an extension, not new.
  REPRO (evidence level 2; the worker's KL block AST-extracted, worker.py:1329-1341, run on a
  real TrainingInputBatch / MinibatchLossNormalization.from_batch):
  repro/skyrl_kl_loss_stepwise.py -- episode A = one step of 4 tokens, episode B = steps of 1 and
  3 tokens, identical per-token log-ratio:
      num_sequences = 3 (rows); per-token KL weight A [1,1,1,1], B step1 [4], B step2 [1.33 x3];
      total KL weight A 4.0, B 8.0.
  Neither episode-weighted (A = B) nor token-weighted (all tokens 1) -- a step-count weighting.
  Searches run (unauthenticated search API, is:issue and is:pull-request):
  "step-wise kl", "step_wise kl_loss", "kl loss sequence mean", "kl_loss normalization".
- token_mean_legacy R12/R14/R16 fail: per-micro-batch normalisation, documented as legacy;
  rejected with step-wise (utils.py:699).
- Related open issues seen in passing: #2873 (DP padding rows counted in whitening /
  reward-KL stats), #2859 (kl_cov/clip_cov receive pre-scaled advantages).

## prime-rl @ 8b7ae88b (branches = native multi-row; submodules deps/pydantic-config,
## deps/verifiers, deps/renderers initialised at the pinned gitlinks)
- ipo (default), icepop, prompt aggregation, length-weighted baseline: pass all relations at
  all points incl. split/DP/micro-batch (token-level losses + one global normaliser with
  zero-advantage tokens pruned from the denominator: payload.py:759-765) -> negative result.
  Independent hand-derived token-mean credit matches to 3.8e-8 (float32 advantages).
- R10 (reward +3) fail k=0: every group becomes "solved all" (reward >= 1) and is dropped
  (train_sink.py:415-421, algo/base.py:42-51) -> zero gradient.  DOCUMENTED:
  docs/algorithms.md:378 ("never train on solved-all (every trainable rollout has reward >= 1)
  or solved-none (no rollout has a positive reward) groups").  Not a bug; a sharp edge for
  rewards outside [0,1] (e.g. a group of rewards {1.2, 2.0} or {-1, -0.2} carries variance but
  is dropped).  Minor inconsistency: metrics.py:301/810 count solved_all with `== 1.0`, the
  filter uses `>= 1.0`.  At most a docs/consistency note; no issue drafted unless asked.
- R09 scale 2.5: mean-only baseline (no std) -> expected.

## NeMo RL @ ecdd5930 (one rollout = one row; split relations non-native)
- Default GRPO (leave-one-out baseline + std normalisation, normalize_rewards=True,
  full_group_std=None) fails R09 (affine reward) and R11 (reward x4) ON-POLICY with direction
  change (err ~1.0), and R07 (duplicate rollouts).  Cause: per-rollout LOO std; when the other
  N-1 rewards are equal the division is skipped (advantage_estimator.py:196-209,
  utils.py:124-252), so that rollout stays on the raw reward scale while its peers are
  normalised.  For binary rewards with G=4 this is every group with exactly one success or
  one failure.  DOCUMENTED: docs/guides/grpo.md:821-833 ("A_i is on the raw reward scale while
  its peers are on the normalized scale"); opt-in fix `adv_estimator.full_group_std: true`
  (PR #5092, commit 3a276d5aa).  -> positive control #2 (harness rediscovers a documented
  scale mix).  Not filed.
- no-loo / dr-grpo (no std): pass all native relations; R09 scale for no-std (expected).
- sequence_mean / gspo: R03 scale-only (fully-masked rows count in global_valid_seqs =
  sum(sample_mask), data.py process_global_batch); R07/R09/R11 inherit the LOO-std effect.
- DP / micro-batch (R12-R14): pass in every mode (global counts + backward_loss_scale).

## miles @ 6a304fee (code reading only so far; no adapter)
- Same baseline pattern as slime: losses.py:158-199 gathers `layout.per_sample(...)` and calls
  `compute_gspo_kl` / `compute_opsm_mask` (math_utils.py:184-245) per *sample*, while
  denominators are per *rollout* via `rollout_mask_sums` (train_data_conversion.py:134;
  "compact siblings share whole rollout total", tests/fast/.../test_rollout_mask_sums.py).
  -> GSPO sequence ratio / OPSM sequence KL are per sibling segment.
  Siblings are real: agentic_tool_call.py:174-179 (v2 sessions returning >1 sample stamp one
  rollout_id on all of them).  miles' own stated unit is the rollout: rewards are normalised
  "one shared reward per rollout, then broadcast to siblings" (train_data_conversion.py:334-),
  loss denominators "reconstruct one token-weighted mean per rollout" (:324-331).
  REPRO (evidence level 2, real functions by AST extraction): repro/miles_gspo_opsm_siblings.py
      one sample   [6]    GSPO ratio per token [0.8187 x6]                OPSM keep [1,1,1,1,1,1]
      two siblings [3,3]  GSPO ratio per token [1.0 x3, 0.6703 x3]        OPSM keep [1,1,1,0,0,0]
  Same tokens, same log-probs; only the storage differs.  On-policy (old == new) both ratios are
  1 and the token gradients coincide -- on-policy gradient tests cannot see it (as in slime).
  Classification: the known baseline class (SkyRL#1278, yeto#602; slime baseline) reproduced
  in miles, not a new class.
- Prior art in miles (search API, several phrasings: "gspo compact", "gspo rollout_mask_sums",
  "opsm sibling", "gspo multi-turn segment", "gspo", "opsm", "sequence-level importance"):
  #2378 (open, 2026-08-11) "GRPO reward normalization overweights rollout samples with
  multiple trajectories" -- same accounting-unit class, reward side; PR #1927 fixed the loss
  side (rollout_mask_sums); PR #1325 (closed) "count each rollout once under fan-out".
  No issue found for GSPO/OPSM per sibling.  Second round (is:issue and is:pull-request each):
  "gspo agentic", "opsm rollout", "gspo sibling", "gspo v2 samples", "gspo multi-turn",
  "opsm multi-turn", "sequence ratio segment", "_normalize_rewards_by_rollout" -> nothing on
  this.  Note: #2378 is still open although per-rollout reward normalisation is in the pinned
  code (PRs #4430/#4432 merged 2026-11-01); worth a comment only if asked.

## H9: slime dp_schedule drops trailing rollouts (Step 4 lead)
- Mechanism: dp_schedule.py:135-147 trains num_rollouts // global_batch_size steps; rollouts past
  that are not placed in any partition.  Documented in the function docstring (:100-103).
  No log line (repro shows 0 log records).
- Do counts vary in practice?  Not on the default path: sglang_rollout.py:589 asserts exactly
  rollout_batch_size groups of n_samples_per_prompt, one sample (= one rollout) each unless an
  agent emits segments (segments share a rollout id and are scheduled together).  Counts vary only
  with custom rollout functions, or with proposals such as open PR #1901 (filter zero-advantage
  samples) / issue #378 (ragged rollouts).
- When does the drop happen on the default path?  When --global-batch-size is set directly and
  does not divide rollout_batch_size * n_samples_per_prompt: arguments.py:2174-2181 validates it
  only together with --num-steps-per-rollout.  repro/slime_dp_schedule_drop.py (real
  build_dp_schedule): 10 rollouts, gbs 4 -> 2 steps, rollouts [8, 9] dropped, 0 log records.
- Are the dropped rollouts the longest?  No: groups are sorted by dataset index before training
  (rollout/base_types.py:57), so the dropped ones are the highest-index prompts of the batch, not
  the slowest or longest generations.  (In the repro the dropped rollouts have lengths 130, 115.)
- Prior art: PR #2065 (open) "drop trailing rollouts when the aligned micro-batch target exceeds
  the sample count" -- dropping is the intended design; no issue about a divisibility check.
  Searches: "global_batch_size divisible", "trailing rollouts dropped", "dp_schedule drop",
  "samples dropped global batch", "global-batch-size rollout_batch_size n_samples_per_prompt".
- Verdict: H9's length-bias hypothesis is not supported (code reading, level 3).  Residual: a
  config-validation gap (silent loss of rollout_batch_size*n % gbs rollouts per step).  Low
  severity; at most a one-line validation suggestion.
