# Adversarial review 1

Reviewed: HEAD `0ec537b` (2026-12-17 15:52 UTC). The repo changed while I was reviewing it:
`9cb1b20` (verl `ppo_loss` wiring, 26 more tests) and `0ec537b` (doc number updates) landed
mid-review. I reviewed both. The patched verl worktree is `/home/user/fw_hist/verl-correction`.

Method: I read every listed file and recomputed a few numbers from the raw outputs with short
scripts (each under a minute, `nice -n 19`):
- E3 paired contrasts and the calibration table, from `eval.jsonl` and `selection.json`;
- coverage of the correction tests, by calling verl's real function through the test module;
- the GPT-2 bf16-sampler vs fp32 log-prob gap, on 26 tokens of the E4 data.

pytest was not run.

Severity scale:
- **S1**: a claim is wrong or unsupported and appears in the abstract or headline.
- **S2**: a material flaw a frontier reviewer will find.
- **S3**: real, but local.
- **S4**: cosmetic.

---

## S1: wrong or unsupported headline claims

### S1-1. Proposition 2 ("exact characterisation") is false as stated
**Where:**
- `THEORY.md:68-77`;
- `paper/main.tex:138-148`;
- abstract `main.tex:33-34`;
- contribution 1, `main.tex:82-84`.

**What is wrong:**
- The condition "∂F(row)/∂ℓ_t depends on ℓ only through ℓ_t" is necessary but not sufficient.
- Counterexample, the paper's own linear case: F(R) = −A·(1/|R|)·Σ_{t∈R} ℓ_t. Here
  ∂F/∂ℓ_t = −A/|R| does not depend on ℓ at all, yet the credit changes with |R|.
- The (⇐) proof says "a function of ℓ_t and episode constants only". It silently drops the
  dependence on the row: its length, its position, its other metadata.
- "Equivalently, F is additive under concatenation" is not equivalent to the first form.
  The per-row token mean satisfies the first form and is not additive.

**Why it matters:** this is the first contribution and the abstract calls it "exact". A
reviewer finds the counterexample in the paper's own next paragraph.

**Fix:**
- State: credits are invariant for every partition and every ℓ iff
  F(R₁⊔R₂) − F(R₁) − F(R₂) is constant in ℓ for all adjacent R₁, R₂. Equivalently,
  F(R) = Σ_{t∈R} f_t(ℓ_t) + c(R), with f_t independent of the row containing t.
- (⇒): singletons define f_t, and invariance gives zero gradient for the difference.
- (⇐) is immediate.
- Relabel it as a tautology ("partition-invariant iff a sum of per-token terms"), not a
  characterisation.

### S1-2. "A storage change silently moves the optimal ε" is contradicted by E3's own tuning data
**Where:**
- abstract `main.tex:50-51`;
- `main.tex:246-247`;
- `EXPERIMENTS.md:102-103`;
- `RESEARCH_LOG.md:44`;
- `NOVELTY.md:25, 64-66`.

**What is wrong:**
- The reward-optimal ε is the same for both units at both learning rates. From
  `selection.json` (calibration seeds):
  - lr 0.002: episode and segment both peak at k=16 (ε_h 0.0064), tied with no-clip (0.583).
  - lr 0.1: both select k=64, the extended grid edge. AUC rises monotonically with ε in both
    arms, and no-clip is best in both (episode 0.9691, segment 0.9692).
- So the optimum is "no clipping" for both units. It did not move.
- What moved is the clip rate at a fixed ε (14.1% vs 19.5%). The "1.5×" comes from arm D,
  which matches clip rates. It is not an optimum of anything.

**Fix:** replace the sentence with "at a fixed ε, turn-level ratios clip ~1.4× more often.
The ε that equalises clip rates is ~1.5× wider. In this toy, the reward-optimal ε is
unbounded for both units." Delete "silently moves the optimal ε" everywhere.

### S1-3. "The unit effect is entirely a clip-rate effect / ε-matching removes it" is contradicted by arm D
**Where:**
- `NOVELTY.md:25` ("equals the clip-rate effect, and ε-matching removes it");
- `NOVELTY.md:64` ("entirely");
- abstract `main.tex:50` ("almost entirely").

**What is wrong:**
- Recomputed from `eval.jsonl`: D − A final = −0.0046 [−0.0055, −0.0037] and AUC −0.0014
  [−0.0016, −0.0012]. Both residuals are clearly nonzero.
- D clips *less* than A (13.27% vs 14.15% on the eval seeds). In a toy where clipping
  always hurts, that makes the matched-rate residual an underestimate.
- D's gradient still has cos 0.95 and relative discrepancy 0.22 against the episode
  gradient (`E3_RESULTS.md:12`): matching the *rate* does not match *which* tokens are
  zeroed.
- At every finite ε at lr 0.1, segment AUC is below episode AUC by 0.004–0.006
  (calibration table). The gap closes only as ε → ∞.

**Fix:**
- Say "matching the clip rate closes 88%; a residual of 12% (significant) remains, which is
  the which-tokens (mismatch) part."
- Drop "entirely" and "removes".

### S1-4. E3's primary endpoint has no power: ceiling plus grid edge
**Where:**
- `EXPERIMENTS.md:67-69, 98-101, 111-113`;
- `main.tex:48-50, 234`.

**What is wrong:**
- The tuned arms sit at lr 0.1, the edge after the one extension, and final reward is
  0.997–0.998 in every tuned arm (A*, E, F, G, H).
- The ±0.01 equivalence margin cannot be violated near a ceiling of ~1.0. The "null of
  interest holds" result is guaranteed regardless of storage.
- At lr 0.1 and the *paper's* ε (0.0004), both units already reach the ceiling on the
  calibration seeds: episode 0.9982, segment 1.0002. So the E1 gap at final reward is
  closed by lr alone. The ε retuning is not needed for that, and C1 vs C2 is not
  identified.
- The only informative contrast, E − A* AUC = −0.0038 [−0.0048, −0.0029], says segment is
  reliably worse after tuning. The abstract leads with the uninformative one.

**Fix:**
- Lead with AUC, or with iterations to reach 0.9.
- Report that lr alone closes the final-reward gap.
- Extend lr upward until performance falls (0.2, 0.5, 1.0) so the tuned optimum is
  interior. That is also where a trust region might start to help, which is exactly the
  regime E3 says it cannot reach.
- E3b's lr grid (`PROTOCOL_E3b.md`) again stops at 0.1, E3's edge. Extend it too.

### S1-5. Paper and correction docs contradict each other on what was implemented and tested
**Where:**
- `main.tex:43` says "48 regression tests";
- `main.tex:92` says "+90/−3 lines, three files with 74 tests";
- `main.tex:309-310` says "Trainer wiring … is not done";
- `correction/README.md` now describes the wiring.

The abstract and the limitations section were not updated after `9cb1b20`.

Overclaim: "We implement it in verl":
- Nothing in verl produces `episode_index` or `episode_num_rows`.
- Co-location is incompatible with `use_dynamic_bsz` (it raises).
- The option therefore cannot be turned on end to end.

**Fix:**
- One consistent statement: "a loss-level hook plus a co-location guard in `ppo_loss`; the
  fields' producer and packing are not implemented; not runnable end to end."
- Use 74 tests everywhere.

---

## S2: material flaws

### S2-1. Proposition 4 is trivial, and its scope is narrower than claimed
**Where:**
- `THEORY.md:150-176`;
- `main.tex:41-42, 87-90, 159-177`;
- `NOVELTY.md:47-51`, ranked #1 "may be new".

**Problems:**
- **The proof is "0·w = 0".** Once a row's clip is active, no multiplicative constant can
  revive its gradient. A reviewer will read it as an observation, not a proposition.
- **The abstract overstates it.** It says "We prove that no detached per-row reweighting can
  remove it [the nonlinear part]". That holds only when a clip is active.
  - With no clip active, a detached per-row weight that uses episode information,
    w_j = exp(m_τ − m_{R_j}), restores the episode credit exactly.
  - The corollary concedes that only *row-local* weights fail there.
- **The boundary is an artefact of restricting to multiplicative weights.** A detached
  per-row *additive shift of the old log-probs*, ℓ^old_t ← ℓ^old_t + (m_{R_j} − m_τ),
  makes every row's mean log-ratio equal m_τ. That reproduces the episode ratio *and* its
  clip decisions exactly, with no change to the loss code.
  - So "no detached per-row fix exists" is false for detached per-row scalars in general.
  - The real content is "one episode-level scalar must cross row boundaries", which is the
    minimality remark of Prop. 5.
- **Novelty:** #7580 already states that `loss_weight` is "not a channel for importance
  ratios". The proposition confirms a stated scope.

**Fix:**
- Demote to a remark: "multiplicative weights cannot undo a clip decision; some
  episode-level scalar must cross row boundaries."
- Add the old-log-prob-shift implementation. It is a useful engineering point: it works in
  slime, SkyRL and TRL without touching their loss functions.
- Remove it from the top of "may be new".

### S2-2. The taxonomy misclassifies sequence-level rollout RS/IS and #8984 as "nonlinear"
**Where:**
- `THEORY.md:85-88, 97-98`;
- `main.tex:38-39, 150-151`.

**What is wrong:**
- verl's `seq_*` rollout RS/IS weights come from log π_old − log π_rollout. They are
  detached and independent of the current ℓ.
- By the document's own definition ("α depends on row structure and not on ℓ"), that
  dependence is **linear**. Episode-level detached weights fix it exactly: compute RS/IS per
  episode and broadcast it.
- #8984's dependence is through rewards and advantages, also not through ℓ.
- Only current-θ ratio objectives (GSPO, geo-mean clipping) are nonlinear in ℓ.

**Fix:** reclassify. This also narrows Prop. 4's scope to GSPO-type ratios.

### S2-3. "Mechanism model fits" is largely circular
**Where:**
- `EXPERIMENTS.md:89-95`;
- `THEORY.md:145-147`;
- `MECHANISM.md`;
- `mechanism.py:43-49, 63-64`;
- `main.tex:243`.

**Problems:**
- **The segment-row agreement is an identity.** The within-turn ICC is the one-way ANOVA
  estimator computed on the same turns whose mean variance is the "observed" value.
  σ²/L·(1+(L−1)ρ̂) ≈ MSB/L = Var(turn means) up to df corrections. Hence 1.377e-07
  "predicted" vs 1.377e-07 "observed".
- **The only out-of-sample row, the episode unit, misses badly at later iterations:**
  - A* iter 100: 2.79e-6 predicted vs 1.04e-6 observed (2.7×);
  - A* iter 300: 6.46e-7 vs 2.18e-7 (3.0×);
  - E1 iter 300: 2.74e-8 vs 3.79e-8 (0.72×).
- **The "zeroed fraction" prediction is a plug-in univariate tail.** It uses in-sample μ±,
  σ² and ρ̂, and it over-predicts segments in 4/4 rows. It is not the bivariate
  *mismatch* model that THEORY §4(b) says is the driver. That model is never tested in E3.
- **The model assumes one ρ for all pairs in an episode.** Real drift is likely nested:
  ρ_within-turn ≠ ρ_across-turns. Then Var(m_u − m_τ) depends on ρ_w − ρ_a. The model as
  written cannot represent heterogeneous drift across turns, which E4's protocol
  (`PROTOCOL.md:115-118`) names as the alternative.

**Fix:**
- Validate out of sample: estimate (σ, ρ) on iteration t or on half the episodes, then
  predict the other half.
- Test the bivariate mismatch probability directly.
- Fit a two-level (turn-within-episode) variance model.

### S2-4. The correction is silently incomplete under GSPO's recommended aggregation, and under rollout correction
**Where:**
- patch docstring `verl-…patch:16-21` ("the same gradient as if it were one row");
- `ppo_loss` wiring;
- `correction/README.md` "What the patch does not do".

**Problems:**
- **The docstring is false outside `token-mean`.**
  - Under `seq-mean-token-mean`, which is verl's GSPO default argument and the docstring's
    recommended mode, per-row means remain a linear dependence.
  - Under `seq-mean-token-sum` and `seq-mean-token-sum-norm`, each episode's weight scales
    with its number of rows.
  - The README notes this in prose. The code accepts the combination without a warning.
- **Rollout correction is still per row.** Sequence-level `rollout_is_weights` and `seq_*`
  RS masks are still computed per row. The "episode ratio" is then mixed with row-level IS
  and RS: still storage-dependent, and not mentioned.

**Fix:**
- In `ppo_loss`, raise unless `loss_agg_mode == "token-mean"`, or unless #7580-style
  weights are present.
- Raise, or document, when `rollout_correction` uses `seq_*` modes.
- Fix the docstring.

### S2-5. The DP all-reduce path is unsafe as an API, and it is advertised as tested
**Where:**
- patch `compute_episode_log_ratio` lines 68, 72-73;
- the README claim that "the all-reduce is already in … and tested".

**Problems:**
- **Shape mismatch:** with `process_group` set and `num_episodes=None`, `n_ep` is inferred
  per rank (`episode_index.max()+1`). Ranks then all-reduce tensors of different shapes.
  NCCL behaviour is undefined: it can hang or corrupt data.
- **Rank-local ids:** the wiring passes `inv`, which is rank-local (0..len(uniq)−1). Reusing
  it with a process group sums unrelated episodes across ranks, silently.
- **No misalignment check:** nothing verifies that all rows of an episode participated in
  *this* collective. Rows of episode e on rank 0's micro-batch 1 and rank 1's micro-batch 2
  give a wrong statistic, silently.
- **Possible deadlock:** with dynamic batch sizing, ranks can have different micro-batch
  counts, so the collective is not called the same number of times.
- **The test covers only the aligned case:** `test_data_parallel_all_reduce` uses
  `num_episodes=2` and global ids, with both ranks calling once.

**Fix:**
- Require `num_episodes` and global ids whenever `process_group` is set.
- All-reduce a third channel, the row count, and assert it equals `episode_num_rows`. This
  is the DP analogue of the co-location guard.
- Document that the collective must be called in lockstep.

### S2-6. The correction tests pass only in the trivial regime
**Where:** `correction/test_verl_episode_ratio.py` and `test_verl_ppo_loss_integration.py`.

**Problems:**
- **They test the algebra under co-location only.** All rows are in one call, so
  "mean of concatenated rows = episode mean" is essentially guaranteed.
- **Production conditions are never exercised:**
  - every tensor is float64; production `log_prob` is fp32;
  - `global_batch_info` is empty, so token-mean is the local mean, not the
    `batch_num_tokens` path verl uses;
  - `token-mean` is the only aggregation mode tested;
  - `rollout_is_weights` is never set.
- **I measured coverage:**
  - 19/40 random seeds actually exercise a row/episode clip-status mismatch;
  - 5/40 have the episode clipped;
  - nothing asserts coverage.
- **I measured the dtype path:** in fp32, 8/200 single-row episodes give a statistic that
  is not bitwise equal to the default per-row mean. The cause is float64 accumulation then
  a cast, and the subtraction happens before the upcast. That is harmless except at knife
  edges, but it contradicts "the same as one row" as an exact statement.

**Fix:**
- Add fp32 tests with `global_batch_info` populated.
- Add a test that asserts `seq-mean-*` + episode unit raises.
- Add a coverage assertion: at least one mismatch per random seed batch.
- Upcast before subtracting: `(log_prob.double() - old_log_prob.double())`.

### S2-7. E4's `rollout` mode is not a fair proxy for production bypass mode
**Where:**
- `PROTOCOL.md:49-52, 105-109`;
- `main.tex:306-308`;
- `THEORY.md:139-141`.

**What I measured:**
- GPT-2 logits at the response positions reach ±150–310.
- At that magnitude, bf16 logit quantisation is 0.5–1.0 per logit before the /0.7
  temperature.
- On 26 tokens (last turns of 3 episodes), fp32-recompute − bf16-rollout log-prob had
  std **0.089** and |max| **0.36**.

**Why that is not representative:**
- This is a GPT-2 logit-scale artefact plus a weight-precision mismatch: an fp32 trainer
  against bf16 weights.
- Production bypass mode compares a bf16 trainer with a bf16 engine on the same weights. The
  differences there come from kernels, and modern models have much smaller logit
  magnitudes.
- The THEORY argument "one bf16 ulp at 1.0 is 7.8e-3" is the wrong quantity. The relevant
  precision is the logits' ulp at their magnitude.
- With σ ≈ 0.09 against ε = 4e-4, the "no prior" question "does rollout mode at k=0
  produce material D?" is answered yes by construction, and the answer will not transfer.

**Fix:**
- Report per-token δ statistics alongside published modern-model mismatch figures.
- Add a bf16-trainer recompute vs bf16 sampler mode.
- Or use a modern small model with a sane logit scale (e.g., a 0.5B instruct model).
- At minimum, state the logit-scale caveat next to every `rollout` number.

### S2-8. E4's predictions are mostly unfalsifiable as specified
**Where:** `PROTOCOL.md:90-109` and `analyze.py`.

- **P1 and P2:** sanity checks, not predictions.
  - At k=0 in recompute mode, `cur` and `old` come from the same deterministic CPU forward,
    so δ ≡ 0 exactly.
  - recon equals episode by construction.
- **P3 ordering "token largest":** guaranteed. A token ratio with ε = 4e-4 clips almost
  everything.
- **P5:** pools Spearman across representations, and `token` is orders of magnitude above
  the rest. Any monotone drift proxy passes. Test within each representation, across k, lr
  and dataset.
- **P6:** near-guaranteed in a regime where drift ≫ ε.
- **P7:** guaranteed. One-turn episodes (18/256 full, 23/256 compact) have exactly zero
  turn-vs-episode discrepancy, and they are all successes.
  - 213/256 and 219/256 episodes sit at the 5-turn cap.
  - n_turns is therefore confounded with success and advantage sign.
  - Fix: restrict to ≥2 turns, and control for success.
- **The quantities that matter have no decision rule:** D vs N, bias coherence, and
  rollout-mode D at k=0.
- **THEORY claims E4 tests the closed-form (μ, σ, ρ, k, n, ε) prediction "(P5, P6)".**
  Neither P5 nor P6 does. The bivariate check in `analyze.py` is not a preregistered
  prediction.

**Fix:** state now, before results, what D/N and coherence values would count as material.
For example: D > N/√(steps per rollout), or coherence above the baseline coherence of g₀
across k.

### S2-9. E4's drift is uncalibrated, and N is a one-sample estimate
**Where:** `replay.py:366-445` and `PROTOCOL.md:39-43, 72-74, 84`.

- **The drift has no realism anchor.**
  - Adam's first step is ≈ lr·sign(g) on all 124M parameters. Gradient-norm clipping does
    not limit it.
  - lr ∈ {1e-6, 1e-5} has no realism anchor: no target KL, and no target episode-unit clip
    fraction such as the ~15% GSPO reports.
  - **Fix:** report the k3 KL and the episode-unit clip fraction per k, and preregister
    "realistic" bands for them.
- **N rests on one split.** `noise_N` uses a single split into two halves, so it is a very
  noisy point estimate.
  - **Fix:** use the 16 per-micro-batch gradients (4 episodes each) for a jackknife or
    variance estimate. `param_grads` already loops over micro-batches.
- **Bias coherence has no baseline.** It uses three k values, so three pairs, with no
  baseline. In 124M dimensions, any shared structure (common-token directions) gives
  nonzero cosines.
  - **Fix:** report cos(g₀ at k, g₀ at k′) as the reference.
- **The effective batch is smaller than reported.**
  - 7/32 (full) and 10/32 (compact) groups have zero advantage.
  - About 79–82% of episodes fail, so the effective batch per minibatch is well below 64.
  - **Fix:** report the number of A≠0 episodes per minibatch.
- **There is one rollout batch per dataset.** Conditions are pseudo-replicated. Say so.

### S2-10. T1 compares the harness with an ablation of itself, not with independent maintainer tests
**Where:**
- `EXPERIMENTS.md:117-239`;
- `benchmark/expert_tests.py:99-134`;
- `main.tex:252-284`.

**Problems:**
- **The X tests are the harness's own relations.** X1 = R12, X2 = R13, X5 = R04, and X3 is
  an R15 variant. They run through the harness's SUT glue (`sut.loss(bb, lps, rt)`, its DP
  and micro-batch emulation), its `make_batch`, its per-SUT `domain`, and its `compare`.
  - So "every layout catch is reproduced by five fixed tests" is close to tautological:
    the same relations on one batch without search.
  - The conclusion (search, shrinking and declarations add nothing) is correct *as an
    ablation*.
  - Calling these "tests a maintainer would write" overstates their independence: a
    maintainer would need the harness's hand-transcribed DP and micro-batch glue
    (LIMITATIONS #4).
- **The FP accounting is asymmetric.**
  - The paper table (`main.tex:269`) gives A3 0 false positives.
  - A3 reached 0 only after 4 post-hoc declaration and calibration revisions on these same
    bugs (`benchmark/RESULTS.md:14-21`; at v4, `verl-5366` post had an FP in one run).
  - X is charged 1 FP under a no-revision rule.
  - polgrad's 0 FP comes from 2 runs.
- **"10/12 > 9/12" means nothing at n = 12.** Report it as indistinguishable.

**Fix:** label the X arm "harness relations on one fixed batch (ablation)", footnote the
FP history, and drop the ranking language.

### S2-11. T1's argument that rescaling bugs are "not constant" is weak
**Where:**
- `EXPERIMENTS.md:189-194`;
- `LIMITATIONS.md:44-46`;
- `main.tex:275-276` ("hides two genuine rescaling bugs").

**What is wrong:**
- dp_size, and in most configurations B, are constant within a run.
- In the benchmark configuration, a missing ×dp_size or 1/B is therefore a constant scale,
  which Adam absorbs (Lemma 1b).
- The real harms are two, and neither is argued:
  - global gradient-norm clipping thresholds;
  - mixing with loss terms aggregated differently, such as KL or entropy.

**Fix:** make that argument, or soften to "strict equality also flags constant-scale
changes, which matter under grad clipping or mixed loss terms".

---

## S3: local issues

1. **The on-policy invisibility claim is fragile in practice.**
   - Where: `THEORY.md:106-110`, `main.tex:153-157`.
   - "No first-minibatch gradient can detect the nonlinear part" needs bitwise-identical
     recompute numerics.
   - verl itself logs `actor/old_logprobs_mismatch_count` (`verl/workers/utils/losses.py`
     in the worktree) because bf16 recompute with a different micro-batch composition is
     not bitwise equal.
   - At ε = 4e-4, the first minibatch is usually already in the noise-driven regime, even
     outside bypass mode.
   - Say so: it strengthens the practical point, and it qualifies T1's "passes on-policy".

2. **Systems-cost claims are loose.**
   - Where: `THEORY.md:208-216`, `main.tex:200`.
   - "+⅓ of a forward-backward" ignores activation checkpointing, which is standard for
     long agent contexts. With checkpointing it is closer to +25%.
   - At the first minibatch the statistic is free: m_τ ≡ 0 with recompute, and it comes
     from the existing old-log-prob forward in bypass mode.
   - "Exact" for the extra-forward option requires the no-grad forward to be bitwise equal
     to the training forward. At GSPO's ε, bf16 noise in m_τ can flip clip decisions.

3. **"Quantile-type aggregates admit no finite statistic" is unproven.**
   - Where: `main.tex:194-195`.
   - THEORY labels it a sketch, but the paper states it as fact. Cite the exact-median
     streaming lower bound, or qualify the statement.

4. **The sequence-form vs token-form equivalence has an unstated condition.**
   - Where: `THEORY.md:32-34`.
   - It requires equal token weights within a unit, w_t = w_u/|u|. State it.

5. **The polgrad scope was not preregistered, and "no glue" is false.**
   - Where: `benchmark/polgrad_arm.py:14-24, 71-77`.
   - The scope classification ("2 in scope") was committed in the same commit as the
     results (`b686136`), so it was not preregistered.
   - "So no glue is involved" is false for `verl_5417`: the PPO-clip loss is hand-written
     and the `agg_loss` arguments are chosen by the authors.

6. **FIXED_SIDE disclosure is incomplete.**
   - Where: `expert_tests.py:52-56`.
   - I checked the effect: neutral on the detection count, because X2 detects df78645 with
     `post` too.
   - With `post`, X would carry 3 FPs (df78645 X1 and X4, plus slime-1372 X4) instead
     of 1.
   - The harness used the same pre-registered rule, so this is fair. Disclose the
     counterfactual FP count.

7. **The live move-the-cut result is tautological under strict equality.**
   - Where: `EXPERIMENTS.md:216-227`.
   - Under strict equality, move-the-cut fails for *any* sequence-ratio objective at any
     δ ≠ 0, including declared segment-level algorithms (HISPO and others).
   - The recommendation "suites should run move-the-cut off-policy" (`main.tex:280-281`)
     needs "against the declared ratio unit". Otherwise it is a false-positive generator
     for intentional designs.

8. **The README is stale and contradicts T1.**
   - Where: `README.md:16-21`, front door.
   - It still says "No expert invariance test or real polgrad run yet". It still
     headlines the harness's 6/8.
   - It links the live page https://unitprobe.vercel.app with that headline, while T1
     concludes "the harness should not be the published artifact".
   - It also says "off-policy probe points were not needed", which conflicts with the
     paper's "must be run off-policy".

9. **The E4 drift path is generated by the episode unit.**
   - The D values are one-step biases at the episode trajectory's points, not divergence
     between trajectories. That is fine, but state it next to every D.

10. **The `minimal_repro.py` direction is hand-picked.**
    - The direction d log π/du = (1, 1, −1) is chosen to produce opposite signs. THEORY §8
      says so; the repro docstring should too.
    - Otherwise "sign flip" (commit `5f77ea8`'s message) reads as a generic phenomenon. In
      parameter space the gradients are orthogonal.

---

## S4: cosmetic and numbers

- **The run count does not reproduce.** "913 runs" (`EXPERIMENTS.md:31`, `main.tex:229`)
  vs tune 384 + tune_ext 123 + eval 300 + drift 60 = 867, or 887 with the 20 mechanism runs.
- **The G divergence wording is slightly off.** `main.tex:240-242` says "for the first
  88–159 iterations of every seed", but 3 seeds never diverge (`EXPERIMENTS.md:80-81` is
  correct).
- **Lemma 1b in the paper drops two caveats** (`main.tex:133-136`): the ε→0 condition and
  the global grad-norm clipping caveat that THEORY keeps.
- **The paper does not compile.** `\input{e4_section.tex}` points to a file that does not
  exist, and `\textsc{E4-ABSTRACT}` is a placeholder.
- **Clipping "never helps" is weakly contradicted on the eval seeds.** F-ep − A* final is
  −0.0009, p = 0.041 unadjusted (Holm 0.16). Not significant after adjustment, but the
  claim is made from 3 calibration seeds only.
- **E3 numbers are consistent across files**: EXPERIMENTS table, `E3_RESULTS.md` and the
  paper. Zeroed fractions are eval-seed `zero_all`. Holm p-values check out.

---

## Checks requested, answered directly

**Lemma 1b (Adam):** correct. With β₁ = 0 and no bias correction,
v₂ = β₂(1−β₂)c₁²g₁² + (1−β₂)c₂²g₂², and the update depends on c₁/c₂.

**Drift variances:** correct under exchangeability with u ⊂ τ.
- Var(m_u) = σ²(1+(k−1)ρ)/k.
- Cov(m_u, m_τ) = (1/kn)·k·σ²(1+(n−1)ρ) = Var(m_τ).
- Var(m_u − m_τ) = σ²(1−ρ)(1/k − 1/n).
- corr = √(Var m_τ / Var m_u).

**The 2.5e-3 example:** correct for n → ∞.

**Proposition 5 clip activity:** correct for verl's GSPO-token form.
- The upper and lower clamp are both functions of the value.
- With A < 0, zeroing at s < 1−ε_l is right, and s > 1+ε_h flows.
- `clamp(max=10)` on the log-ratio is a function of the value.
- Dual-clip (c), if ever used, is also a function of the value.
- Ties inside the band: `torch.maximum` splits the gradient ½/½ between two branches with
  equal derivative, which sums correctly.
- Caveat: with token-varying advantages, the "episode objective" is defined only in token
  form.

**Proposition 4 quantifiers:** ∃ data ∀ w is the correct order, and the proof is valid for
multiplicative weights. See S2-1 for scope and triviality.

**Proposition 2:** the iff is not proved; (⇐) is false (S1-1).

**Novelty against the prior art:**
- The qualitative observation is SkyRL #1278.
- The linear part, its fix and its training impact are #7580 and OMA.
- The test method is #8984.
- The "clip unit changes the update" phenomenon is arXiv 2301.10919.
- The correction is a one-line substitution in verl's existing GSPO-token code, which
  already takes a detached sequence log-ratio.
- What remains is: a tautological characterisation, a trivial impossibility, an obvious
  correction, a textbook design-effect variance model, a ceiling-limited toy, and a pending
  GPT-2 replay.
- The ledger is honest, but the "may be new" ranking overrates item 1.

**Patch in verl's context:**
- Correct when an episode's rows are co-located in one micro-batch, in `token-mean`
  mode, with no sequence-level rollout correction.
- It is silently incomplete in other aggregation modes and with rollout correction
  (S2-4).
- The DP path is hazardous (S2-5).
- The statistic is at the current θ in co-location mode. A stale statistic is impossible
  there, because the guard raises when rows are split.
- The tests could pass with a patch that is wrong in production: they use float64 and an
  empty `global_batch_info` only (S2-6).

---

## Overall verdict

**As it stands**, a frontier post-training team would read this as a careful, unusually
honest engineering note. It is not a research result:
- "If you store agent episodes as several rows and use GSPO, the ratio unit follows storage.
  With ε ≈ 4e-4, clip decisions are noise-driven. All-reduce (Σδ, n) per episode, or shift
  old log-probs per row."
- That is worth a checklist line and a framework PR.
- The theory is elementary, and partly misstated (S1-1, S2-1, S2-2).
- The only training evidence is a toy where clipping never helps, and its headline
  framing is contradicted by its own data (S1-2, S1-3, S1-4).
- The real-model experiment has a proxy problem: GPT-2 logit scale, uncalibrated drift
  (S2-7, S2-9).

**The single result that would most change this:** a paired, multi-seed training run on a
modern model (≥1B, e.g. a Qwen3-1.7B/4B-class instruct model) in a real framework (verl),
on a multi-turn agent task, in the bf16 vLLM+FSDP setting.
- Compare row-unit GSPO, episode-unit GSPO (this patch) and token-level PPO/GRPO.
- Give each arm equal-budget ε/lr tuning, or a matched clip rate.
- Report task success, stability (KL and entropy blow-ups) and logged clip-mismatch
  fractions.
- A reproducible difference makes this a paper. A clean null in the regime where clipping
  matters is also publishable, and it would settle the HISPO/GSsPO/CM-GSPO "unit vs
  effective clip" question.

**A cheaper partial substitute:** compute D_c and clip-mismatch fractions from real logged
(ℓ, ℓ^old, ℓ^rollout) of a production GSPO multi-turn run. That needs no gradients, and it
shows whether the mismatch regime occurs outside GPT-2.
