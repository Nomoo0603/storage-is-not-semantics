# Theory: when does the storage representation of a trajectory change the policy gradient?

Status labels:
- **proof**: complete argument here;
- **sketch**: argument outline, details routine;
- **conjecture**;
- **empirical**: points to an experiment.

Rigor is not the same as novelty. §9 says which pieces are elementary and which, as far
as our search found (NOVELTY.md), are not written down elsewhere.

## 0. Setup
- **Episode.** An agent episode τ has model-generated tokens t = 1..n_τ.
  - Token t was generated in context h_t, so ℓ_t(θ) = log π_θ(y_t | h_t).
  - With full-history storage, h_t is the running history. With compaction or
    sub-agents, h_t is whatever that call saw.
  - The old log-prob is ℓ_t^old, and δ_t = ℓ_t − ℓ_t^old.
  - The advantage A_τ is episode-level, which is the setting of GRPO/GSPO with an outcome
    reward.
- **Storage representation P.** It assigns each model token to a *row* (a "sample" in
  slime, a "sequence" in verl). It does not change h_t. Changing h_t is compaction, which
  is a different policy evaluation (§7).
- **Loss and credit.** A framework turns rows into a scalar loss L_P(ℓ). The per-token
  credit is c_t^P = ∂L_P/∂ℓ_t, and the parameter gradient is g_P = Σ_t c_t^P ∇θℓ_t = Jᵀc^P,
  with J the (#tokens × d) Jacobian.
- **Discrepancy measures:** D(P,Q) = ‖g_P − g_Q‖/(‖g_Q‖+ε) and C(P,Q) = cos(g_P, g_Q).
  D_c and C_c are the same quantities on credits.

**Unit-ratio family.** One ratio per *unit* u (a row, or the whole episode):
s_u = exp(m_u), with m_u the mean of δ over u's tokens. The clipped surrogate for
advantage A gives the token loss max(−s_u A, −clip(s_u, 1−ε_l, 1+ε_h)A). Tokens are
weighted w_t, e.g. per-episode token mean 1/(n_τ B). When the token weights are equal
within each unit (w_t = w_u for t ∈ u, true for token-mean and per-episode token-mean
aggregation), sequence-form GSPO and GSPO-token give the same credit. Proof: the sequence
form has ∂s_u/∂ℓ_t = s_u/|u|, summed over the |u| tokens of u with weight w_u each; the
token form has ∂ŝ_t/∂ℓ_t = s_u. With unequal weights within a unit, the sequence form gives
every token of u the unit's mean weight. The credit is then:

> c_t = −w_t · A · s_{u(t)} · a_{u(t)},  where a_u = 1 unless the clip is active on the
> gradient side (A>0 and s_u > 1+ε_h, or A<0 and s_u < 1−ε_l), in which case a_u = 0.

Token-level PPO/GRPO is the case u = {t}.

## 1. Credit vs gradient (proof; elementary)
**Lemma 1.** g_P − g_Q = Jᵀ(c^P − c^Q). Hence:
- c^P = c^Q implies g_P = g_Q for every model.
- For a fixed model, g_P = g_Q iff c^P − c^Q ∈ ker Jᵀ.
- If the score vectors {∇θℓ_t} are linearly independent, gradient equality holds iff
  credit equality does.

Independence fails whenever two occurrences share (h, y). Then only the sum of their
credits is identified. This is why `unitprobe` keys credit by token identity. With
d ≫ #tokens and distinct contexts, independence is generic, but it is not guaranteed
(e.g. a tied or low-rank parameterisation).

E4 measures D_c and D separately rather than assuming they agree.

**Lemma 1b (gradient ≠ update; proof).**
- Adam with ε→0 is invariant to replacing every g_k by c·g_k with a constant c > 0, since
  m_k/√v_k is homogeneous of degree 0.
- It is not invariant to step-dependent scales g_k → c_k g_k. Two steps suffice: with
  β₁ = 0, the second update (without bias correction) is c₂g₂/√(β₂(1−β₂)c₁²g₁² + (1−β₂)c₂²g₂²). That depends on c₂/c₁.
- A "pure rescaling" whose scale depends on data, the micro-batch, the number of rows or
  the iteration is therefore *not* harmless under Adam. Example: a divisor equal to the
  number of rows in the micro-batch, which changes with segmentation.
- Global grad-norm clipping makes even a constant scale matter whenever the threshold is
  active.
- Clip-zeroing (§4) is not a rescaling at all.

## 2. Which objectives are storage-invariant (proof; a tautology, stated for precision)
Adversarial review 1 (S1-1) found the earlier statement of this proposition false:
- It claimed invariance iff "∂F(row)/∂ℓ_t depends on ℓ only through ℓ_t".
- The per-row token mean F(R) = −A·(1/|R|)Σ_{t∈R} ℓ_t satisfies that condition, yet it is
  not invariant: the credit −A/|R| depends on the row's length.
- The (⇐) step had silently dropped the dependence of the credit on the row itself.

The corrected statement follows.

**Proposition 2.** Consider a loss Σ_rows F(row) plus terms constant in ℓ, where each
F(R) is differentiable in (ℓ_t)_{t∈R}. Credits are invariant under every re-partition of
every episode, for all ℓ, iff F(R) = Σ_{t∈R} f_t(ℓ_t) + c(R), with f_t independent of
which row contains t and c(R) constant in ℓ. Equivalently, F(R₁⊔R₂) − F(R₁) − F(R₂) is
constant in ℓ for all adjacent R₁, R₂.

*Proof.*
- (⇐) The credit of t is f_t′(ℓ_t) in every partition.
- (⇒) Define f_t from the singleton partition: f_t′ is t's credit there. Take any row R
  in any partition. Invariance says ∂F(R)/∂ℓ_t = f_t′(ℓ_t) for every t ∈ R. So
  F(R) − Σ_{t∈R} f_t(ℓ_t) has zero gradient in ℓ, and is therefore c(R). ∎

This is a tautology: "partition-invariant iff a sum of per-token terms". It is stated only
to fix vocabulary for the failure modes below.

The failures are best sorted by *what the cross-token or row dependence passes through*,
because that decides which fix works:
- **(i) Structural weights.** The credit is α_t^P × (partition-free credit), and α depends
  on row structure (lengths, counts) only.
  - Examples: a per-row token mean (seq-mean-token-mean), seq-mean-token-sum modes,
    per-row KL or entropy normalisation.
  - Fix: detached per-row weights computed from episode structure, which is exact. This
    is verl #7580's `loss_weight`; outcome–mass alignment (OMA) addresses the same class.
- **(ii) Detached value-dependent weights.** These are weights or masks computed per row
  from log-prob *values*, outside the differentiable path.
  - Examples: verl's sequence-level rollout IS and RS (`seq_*` modes).
  - In decoupled mode they are computed from log π_old − log π_rollout, which does not
    depend on the current ℓ at all.
  - In bypass mode they are computed from the current log-probs, but detached
    (`rollout_corr_helper.py:638` at 6e278ed7: `rollout_is_weights.detach()`).
  - Fix: compute them per episode and broadcast to rows. That is exact, because they are
    multiplicative weights or masks that never sit inside a clip.
  - The earlier version of this document called these "nonlinear". That was wrong (review
    S2-2).
- **(iii) Differentiable value dependence inside a clip.**
  - Examples: GSPO and GSPO-token sequence ratios, and geometric-mean ratio clipping.
  - The clip decision for token t is a function of a row aggregate of the *current* δ, so
    other tokens' values decide whether t gets any gradient.
  - Fix: one episode-level statistic must cross row boundaries (§5–6). Multiplicative
    weights alone cannot do it (Remark 4).
- **(iv) Advantage-level dependence.** The row structure enters through rewards and
  advantages, not through the loss in ℓ.
  - Example: verl #8984, where a reward KL is summed per row and then passes through the
    group std.
  - This is a data-pipeline issue, and is outside the credit analysis.

| operation (as stored per row) | invariant? | kind |
|---|---|---|
| token ratio + token clip (PPO/GRPO/DAPO), weights from episode constants | yes | – |
| token-mean over the whole batch's tokens | yes | – |
| per-row token mean, then mean over rows | no | (i) structural |
| per-row KL / entropy normalisation | no | (i) structural |
| sequence-level rollout IS / RS (sum/mean/max of log-ratio per row) | no | (ii) detached value weight |
| GSPO / GSPO-token, sequence ratio per row | no | (iii) differentiable, inside clip |
| reward KL summed per row (verl #8984) | no | (iv) advantage-level |

## 3. On-policy invisibility (proof)
**Proposition 3.** If δ ≡ 0, meaning old log-probs were recomputed by the same numerics at
the same θ, then every s_u = 1 and no clip is active, since 1 lies inside
(1−ε_l, 1+ε_h). So c_t = −w_t A_τ, and only the linear part of the representation
dependence is visible.

Consequences:
- If the recompute is bitwise identical, no on-policy test and no first-minibatch gradient
  can detect the type-(iii) part.
- **The hypothesis is fragile in practice** (review S3-1). Bitwise identity fails in
  common setups:
  - verl logs `actor/old_logprobs_mismatch_count` (`verl/workers/utils/losses.py`) because
    a bf16 recompute with a different micro-batch composition is not bitwise equal to
    the training forward.
  - At GSPO's ε (≈4e-4), such numerical δ can already move clip decisions at the first
    minibatch.
- When old log-probs come from a different numeric path, δ ≠ 0 at the first minibatch,
  and the dependence is present "on-policy". The main example is bypass mode, which uses
  the sampler's bf16 log-probs. E4 measures this on GPT-2, but GPT-2's logit scale makes
  that measurement a poor proxy for production (PROTOCOL amendment 1, item 7).
- The same caveat applies to the on-policy passes in T1's live table (EXPERIMENTS.md),
  which used exact float64 δ = 0.

## 4. How big is it? A drift-heterogeneity model (sketch + empirical)
Take an episode of n tokens and a unit u ⊂ τ of size k. Assume δ_t is exchangeable within
the episode, with mean μ, variance σ² and pairwise correlation ρ. Then:

- Var(m_u) = σ²(1 + (k−1)ρ)/k.
- Cov(m_u, m_τ) = Var(m_τ) = σ²(1 + (n−1)ρ)/n.
- Var(m_u − m_τ) = σ²(1−ρ)(1/k − 1/n).

**(a) Unclipped regime.** Here c^P_t/c^τ_t = exp(m_u − m_τ). The relative credit
discrepancy is ≈ RMS(m_u − m_τ) = σ·√((1−ρ)(1/k − 1/n)). For σ = 0.01 and k = 16 this is
≈ 2.5e-3, which is negligible.

**(b) Clipped regime.** A token's credit is either ≈ −wAs or exactly 0. The discrepancy
is dominated by *clip-status mismatch*, where unit and episode fall on opposite sides of
b = log(1+ε_h) (for A > 0):

  P(mismatch) = P(m_u > b, m_τ ≤ b) + P(m_u ≤ b, m_τ > b).

Under a Gaussian approximation, (m_u, m_τ) is bivariate normal with corr = √(Var m_τ/Var m_u).
The squared relative credit discrepancy is then ≈ P(mismatch), weighted by s²A².

What the model implies:
- **The driver is within-episode drift heterogeneity σ²(1−ρ), not drift size.** If all
  tokens of an episode drift together (ρ → 1), then m_u = m_τ and the representation is
  irrelevant at any drift.
- **The ε scale matters.** The mismatch probability is large when b is within about one
  unit-mean standard deviation of μ.
  - GSPO's ε (3e-4..4e-4) is tiny next to realistic unit-mean deviations. One bf16 ulp at
    1.0 is 7.8e-3, and per-token train/inference log-ratio noise is often of that order
    (E4 measures it).
  - So clip decisions are driven by noise, and storage changes which tokens they zero.
  - With PPO's ε = 0.2, b sits many standard deviations out, and mismatch is rare.
- **Prediction from logs alone.** Given logged (δ_t) and the partition, D_c is
  computable exactly without gradients. The parametric model gives approximations from
  (μ, σ, ρ, k, n, ε).
- **What E3 does and does not validate** (review S2-3):
  - The segment-unit variance "agreement" in `MECHANISM.md` is close to an identity.
    The within-turn ICC is estimated from the same turns whose mean variance it then
    "predicts".
  - The one out-of-sample row, the episode unit, is off by 2.7–3.0× at later iterations.
  - The zeroed-fraction check is a univariate plug-in tail, not the bivariate *mismatch*
    probability above.
  - So E3 does **not** validate the mismatch model. An out-of-sample check is needed:
    estimate (σ, ρ) on half the episodes and predict the other half's mismatch fraction.
  - **Done on E6's real drift (exploratory, after E6's preregistered results were
    read;** `experiments/e6_qwen_replay/results/mismatch_model.md`).
    - The fit uses μ by advantage sign, σ, and a one-way ICC for ρ on one half of each
      condition's episodes. It predicts the other half's turn-vs-episode mismatch, using
      the real turn and episode lengths.
    - Over 38 held-out halves, the mean absolute error is 0.053. The trivial predictor, the
      other half's observed fraction, gets 0.054.
    - The model is close at small and moderate drift (lr 3e-8, 1e-6, and rollout mode). It
      over-predicts at the largest drift (lr 1e-5, k = 1 and 3: 0.12–0.14 vs 0.03–0.11).
    - So it recovers the magnitude from drift statistics alone, but no better than
      measuring the mismatch. Extrapolation to another ε is untested.
  - **E6 also bears on the bullets above.**
    - E6 confirms that the mismatch is not monotone in drift size, as the model implies:
      it is 25–30% at lr 1e-6 and 4–19% at lr 1e-5, where both units clip the same tokens.
      E6's own preregistered P4, written before this was thought through, predicted
      monotonicity and failed.
    - The estimated ρ is about 0–0.02, so real drift here is close to independent across
      tokens. The turn mean is then noisier only because it averages fewer tokens.
  - **Repeated on E4's GPT-2 drift (exploratory, after E4's results were read;**
    `experiments/e4_gpt2_replay/results/E4_RESULTS.md`, "Mismatch model", and
    `E4_EXPLORATORY.md`).
    - The fit is the same: on even-indexed episodes, predicting the odd ones, in 28
      conditions (both datasets, both lrs, recompute k ≥ 1 and rollout mode).
    - Out-of-sample MAE is 0.058, against 0.071 for the trivial predictor (the even half's
      observed fraction). Spearman between observed and predicted is 0.60.
    - The model under-predicts in 19 of 28 conditions.
    - The in-sample ρ is −0.006 to 0.023: again close to independent across tokens.
  - **Across both models,** the model is modestly better than trivial on one and tied on
    the other. It is a usable order-of-magnitude account of the mismatch from drift
    statistics alone. It is not validated as a predictor, and it has not been tested at
    another ε.
- **Exchangeability is a strong assumption.** Real drift is plausibly nested
  (ρ_within-turn ≠ ρ_across-turns). Var(m_u − m_τ) then depends on the difference, and a
  single-ρ model cannot represent heterogeneous drift across turns. A two-level variance
  model is the natural extension; it has not been fitted.

## 5. Multiplicative weights cannot undo a clip decision (remark; elementary)
An earlier version called this "Proposition 4" and ranked it first among possibly-new
results. Adversarial review 1 (S2-1) showed it is trivial and narrower than stated:
- The proof is 0·w = 0.
- With no clip active, a detached per-row weight that uses episode information,
  w_j = exp(m_τ − m_{R_j}), *does* restore the episode credit.
- A detached per-row *additive* shift of the old log-probs restores even the clip
  decisions.

What survives:

**Remark 4.**
- **(a) Multiplicative weights.** Take any loss of the form Σ_j w_j L^GSPO(R_j), with
  detached w_j ≥ 0 computed from any information. It differs from the episode objective
  whenever some row's clip is active on the gradient side and the episode's is not. For
  t ∈ R₁ the row loss is locally constant in ℓ_t, so the credit is w₁·0 = 0, while the
  episode credit is −w_t A s_τ ≠ 0. ∎
  - Such data exist for every m ≥ 2: make m_{R₁} > log(1+ε_h) ≥ m_τ.
  - Restricting to *row-local* weights, which see only R_j's own data, fails even with
    no clip active. The required w_j = exp(m_τ − m_{R_j}) depends on other rows.
- **(b) An additive old-log-prob shift works.** Set ℓ^old_t ← ℓ^old_t + (m_{R_j} − m_τ),
  detached, for t ∈ R_j. Then every row's mean log-ratio equals m_τ. The *unchanged*
  per-row GSPO computes s_τ and the episode's clip decision, so its credit equals the
  episode credit, given equal token weights within rows (§0). ∎
  - Checked in `minimal_repro.py` and through verl's real `ppo_loss`
    (`correction/test_verl_ppo_loss_integration.py`, 10 cases).
  - It needs m_τ at the current θ, the same statistic as Prop. 5. It only delivers that
    statistic through an existing input, so frameworks need no loss-code change.
  - Anything else that reads old log-probs (logged KL and clip fraction, decoupled-mode
    rollout IS) must see the unshifted values.

*Content.* Neither part is deep. Together they say that the fix for type-(iii) dependence
is "one episode-level scalar per episode crosses row boundaries", in either channel, and
that weight-based fixes cannot supply it:
- verl #7580's per-row `loss_weight`;
- outcome–mass alignment;
- normalised per-segment contributions (Glasseek/Bathys CM-GSPO).

#7580 already states that `loss_weight` is "not a channel for importance ratios", and OMA
leaves ratios and clipping unchanged. So this confirms a stated scope rather than finding
a gap in those works.

## 6. The exact correction and its minimal cost (proof + sketch)
**Proposition 5 (sufficient statistic).** Suppose a token's credit depends on other tokens
only through an aggregate Φ_τ = ⊕_{t∈τ} φ(δ_t) for a commutative monoid ⊕:
- GSPO: (Σδ, n) under (+, +);
- sequence-level max-RS: max δ.

Then the following is exact under any storage partition:
1. Each row computes its partial aggregate.
2. One scatter-add / all-reduce keyed by episode id combines the partials.
3. Each token's surrogate uses ŝ_t = exp(ℓ_t − sg[ℓ_t] + sg[m_τ]) (GSPO-token form).

The resulting credit is −w_t A s_τ a_τ, identical to the episode objective under equal within-row token weights (§0). Each row's
backward is independent, and no other row's graph is retained.

*Proof.* ŝ_t has value s_τ and ∂ŝ_t/∂ℓ_t = s_τ. The clip activity is a function of the
value only, hence equal to a_τ. With the per-episode token-mean weight this reproduces
§0's credit. ∎

Implemented as `recon` in E3 (`e3.py`) and E4 (`replay.py`), where it matches the episode
gradient (EXPERIMENTS.md).

**Minimality.**
- The credit is a non-constant function of m_τ (through s_τ, and a_τ near the band). So at
  least one real number per episode must cross row boundaries.
- (Σδ, n) is a 2-scalar statistic, and n is usually already known. This is optimal up to
  a constant.
- Objectives whose cross-token dependence is not a finite monoid aggregate (a median, a
  quantile, within-sequence adaptive clipping) are *conjectured* to need all of the
  episode's δ, or an approximate sketch. Not proved here; the standard lower bounds for
  exact streaming quantiles suggest it.

**Systems cost.** m_τ must be computed at the *current* θ before any row of τ is
back-propagated. There are three ways:
1. **Co-locate** all rows of an episode in one micro-batch. Zero extra compute, but it
   constrains packing, and it fails exactly when rows were split because the episode does
   not fit, e.g. compaction for context length.
2. **One extra no-grad forward** over the minibatch, then an all-reduce of
   (Σδ, n) per episode, which is O(#episodes) floats. No graph retention.
   - Cost ≈ +1 forward. That is about +⅓ of a forward+backward without activation
     checkpointing, and about +¼ with it (the backward then re-runs the forward).
   - It is free at the first minibatch: m_τ ≡ 0 with recompute, and in bypass mode it
     comes from the existing old-log-prob forward.
   - Exact only if the no-grad forward is numerically identical to the training forward.
     At GSPO's ε, bf16 noise in m_τ can flip clip decisions.
3. **Retain graphs** until the statistic is known: memory grows with the minibatch.

Interactions:
- Under DP, rows of one episode on different ranks need the same all-reduce.
- The aggregate must use the loss mask: rejected or masked tokens are excluded. Including
  them is verl #8636's "rejected tokens pollute the sequence ratio".
- With several minibatches per rollout, the statistic must be recomputed at each step's θ.
  A stale statistic, such as one computed at rollout time, is exact only at the first
  minibatch.
- Under compaction the aggregate still runs over all of the episode's tokens, each with
  its own context. No joined sequence is needed.

## 7. Boundary taxonomy: when is a split a bug?
| boundary | what changes | is unit-ratio dependence a bug? |
|---|---|---|
| storage only (packing, max-length chunking, step-wise rows of one history) | rows only | yes, if the declared objective is episode-level (GSPO "sequence" = the reward unit) |
| semantic turns stored as rows | rows only | same: a turn is a storage choice unless the algorithm declares turn-level IS |
| compaction / summarisation | h_t changes (a different conditional) | the ratio unit is still a choice: per-episode ratio via §6, or per-segment by design. The *log-probs* differ by construction, and that is not a storage effect |
| sub-agent branches / separate histories | h_t and the episode structure | defining "the episode" is itself a modelling decision |
| intentional segment-level optimisation (HISPO, GSsPO, CM-GSPO, "Chunked MDP", A²TGPO turn clipping) | declared unit | **not a bug.** It is a different algorithm. The issue is only when the unit follows storage silently, not by declaration |

Rule used throughout: an alternative objective is classified as a bug only with evidence
that the intended contract was the episode unit. Examples of such evidence:
- documentation of GSPO as sequence-level;
- a framework issue acknowledging it (SkyRL #1278);
- a maintainer statement.

## 8. The constructed counterexample (constructed example; verified)
`experiments/counterexample/`:
- Token ratios (a, a⁻², a) with a = 0.9992 and ε_h = 4e-4.
- Two partitions A = {1|2,3} and B = {1,2|3} have identical loss value and clip fraction,
  but opposite directional derivatives along a chosen direction: A gives −0.333067 and B
  gives +0.333067 (`results.json`, `exact_reviewer`, `token/A` and `token/B`). The unsplit
  trajectory gives −0.333333. *(An earlier version of this section swapped the labels A and
  B relative to `verify.py`; corrected 2026-12-17.)*
- Verified in exact arithmetic, by autograd and finite differences in float64 and float32,
  and in all 7 GSPO modes of 5 frameworks.
- It disappears in bfloat16: the ratios quantise.
- In the full parameter space of a tabular softmax policy, the two partitions' gradients
  are **orthogonal (cos 0.0000)**, not opposite.

So it shows that "same loss, same diagnostics" does not imply "same update". It does not
show prevalence.

## 9. What is new here, honestly (revised after adversarial review 1)
- **Elementary, stated for precision:**
  - Lemma 1 and 1b;
  - Proposition 2, a tautology;
  - Proposition 3, on-policy invisibility, with its practical fragility;
  - Remark 4, multiplicative weights cannot undo a clip, while an additive old-log-prob
    shift can.
- **Engineering, probably obvious to practitioners, not found written down:**
  - Proposition 5: the correction, its monoid form and cost options;
  - the old-log-prob-shift route, which needs no loss-code change.
- **The four-way classification of §2** is useful for choosing a fix: structural weight,
  detached value weight, differentiable-inside-clip, advantage-level. We have not found it
  stated, but it is a classification, not a theorem.
- **The mismatch model of §4** is a textbook design-effect calculation applied to clip
  decisions. E3 does not validate it. Out of sample it ties the trivial predictor on E6
  and beats it modestly on E4 (MAE 0.058 vs 0.071; §4, exploratory).
- **Open:** a sharp characterisation of when D ≠ 0 *changes training outcomes*.
  - E3: in a toy where clipping never helps, the final-reward gap vanishes once the lr is
    tuned. A small, statistically reliable AUC gap remains, and matching the clip rate
    leaves a reliable residual.
  - E3b tried to make clipping useful in the toy and could not: in all three regimes the
    best clipped configuration beat the best unclipped one by at most 0.0010 (criterion
    0.02). The toy cannot answer the question.
  - E4 (GPT-2) and E6 (Qwen2.5-0.5B-Instruct) are fixed-data gradient replays. They
    measure the per-step gradient difference against minibatch noise, not outcomes.
  - Training on a modern model (E5) is not run.

## 10. Does the storage discrepancy shrink like noise? Bias–variance scaling (proof; elementary)
Written before any E7 result existed. The question: as the batch grows, does
Δ_B = g_turn(B) − g_ep(B) shrink at the same rate as minibatch sampling noise, or does a
systematic part persist?

### 10.1 Setup and an exact decomposition
- **Unit of sampling.** A complete GRPO group g: one prompt drawn i.i.d. from the task
  distribution and G rollouts from π_old. Advantages are computed inside the group, so
  everything a group contributes depends only on that group, given (θ_old, θ).
- **Aggregation.** Per-episode token mean, then a mean over episodes: GSPO's own form and
  verl's `seq-mean-token-mean`. A batch B of n complete groups has n·G episodes, and the
  loss of B is exactly the mean of the n per-group losses. Hence, for every storage unit R,

      g_R(B) = (1/n) Σ_{g∈B} G^R_g,    G^R_g = (1/G) Σ_{e∈g} (1/|e|) Σ_{t∈e} c̃^R_t ∇_θ ℓ_t,

  where c̃^R_t is the per-token credit of the GSPO surrogate with ratio unit R.
- **Independence.** The G^R_g are i.i.d. across groups when θ does not depend on the
  evaluated groups. Two cases:
  - in E7, θ is fitted on a separate pool;
  - in production, minibatch k's θ is fitted on the other minibatches of the same rollout
    batch. Those are independent groups if minibatches hold complete groups.
- **Definitions.** Let Δ_g = G^turn_g − G^ep_g (any R in place of turn). Let b = E[Δ_g],
  Σ_Δ = Cov(Δ_g), μ = E[G^ep_g] and Σ_G = Cov(G^ep_g). Then, exactly, for every n:

      E[Δ_B] = b,    Cov(Δ_B) = Σ_Δ / n,    E‖Δ_B‖² = ‖b‖² + tr Σ_Δ / n,
      E‖g_ep(B) − μ‖² = tr Σ_G / n.

  b is the **systematic** part: the difference between the two objectives' expected
  gradients. tr Σ_Δ/n is the part that averages out.

### 10.2 Token-mean aggregation (verl's default `token-mean`)
Here the normaliser is the batch's token count. Then Δ_B = Σ_g D_g / Σ_g T_g is a ratio
estimator (D_g unnormalised, T_g the group's token count). By the delta method:

    E[Δ_B] = b_tok + O(1/n),   b_tok = E[D_g]/E[T_g],
    Cov(Δ_B) = Cov(D_g − b_tok T_g) / (n E[T_g]²) + O(n⁻²).

The O(1/n) ratio bias vanishes with n, so it cannot masquerade as a persistent b. The
conclusions below hold with b_tok in place of b. E7 measures the episode-mean form, as E4
and E6 did.

### 10.3 What the two hypotheses predict
- Relative to the true gradient: D(n)² = E‖Δ_B‖²/‖μ‖² = β² + σ_Δ²/n and
  N(n)² = σ_G²/n, with β² = ‖b‖²/‖μ‖², σ_Δ² = tr Σ_Δ/‖μ‖² and σ_G² = tr Σ_G/‖μ‖².
- The ratio E4 and E6 reported (D/N_mb, at one n) estimates

      ρ(n)² = D(n)²/N(n)² = n β²/σ_G² + σ_Δ²/σ_G².

- **No systematic part (b = 0):** ρ is constant in n. E4's 0.34–0.85 would then hold at
  every batch size.
- **Systematic part (b ≠ 0):** ρ grows like √n once n ≫ n_× = tr Σ_Δ/‖b‖². The systematic
  part exceeds the gradient's own sampling noise once

      n > n* = tr Σ_G / ‖b‖²    (in complete groups).

- **b = 0 is not a plausible null.** b is a fixed function of (π_old, θ, task, ε, unit).
  Nothing forces it to vanish:
  - the clip region is asymmetric in the sign of A;
  - drift is correlated with A;
  - the turn mean is a noisier statistic than the episode mean.

  Only the correction has b = 0 identically, because its credit is the episode credit in
  real arithmetic. (In fp32 the two credits differ by summation order, ~1e-7 relative in
  E7's gates; that is rounding, not a systematic part.)
  **The decisive quantity is therefore n*, not whether b ≠ 0.**
  - Production GSPO batches hold roughly 64–512 prompts per step.
  - If n* lies in that range, the systematic part matters per step at production scale.
  - If n* ≫ 512, it is invisible per step at any batch a team actually uses.

### 10.4 Accumulation over steps, and E4's 15–26-step prediction
- Under a fixed-θ approximation with independent batches, after T steps at batch n the
  accumulated bias is T b and the accumulated noise has covariance T Σ_G/n.
- They are equal in norm at T* = n*/n. **What matters is the total number of groups
  processed, n·T, not n or T separately.**
- **E4's T_c is a different horizon (corrected 2026-12-18, before any E7/E8 result).** E4
  compared the *whole* accumulated difference, bias plus its own variance, with accumulated
  noise. With m = E‖Δ_B‖² = ‖b‖² + tr Σ_Δ/n and V = tr Σ_G/n, the expected squared norms after
  T steps are T m + T(T − 1)‖b‖² and T V. They are equal at

    T_c = 1 + (V − m)/‖b‖² = (tr Σ_G − tr Σ_Δ)/(n ‖b‖²) = (n* − n_×)/n,

  which is E4's 1 + (T* − 1)/c with T* = V/m and c = ‖b‖²/m. So T_c ≤ T* = n*/n, with equality
  only when Δ has no variance of its own.
- E4's exploratory T_c ≈ 15–26 steps was measured on minibatches of 64 episodes, about
  8 groups. It therefore predicts **n* − n_× ≈ 120–210 groups**, i.e. T_c(n = 8) ≈ 15–26, not
  n* ≈ 120–210 (an earlier version of this section said the latter). E7 estimates T_c(8)
  directly from its estimates of ‖b‖², tr Σ_Δ and tr Σ_G; E8 observes it along a trajectory.
  Along a trajectory, ‖b‖² is replaced by U_Δ = mean over s ≠ t of ⟨Δ_s, Δ_t⟩, which is ‖b‖² only
  if b is the same at every step. Measured (E8, episode arm): U_Δ = 0.163 ± 0.097 against
  ‖b‖² = 1.24 at fixed θ, so T_cross = 53.5 [23.8, ∞) steps against E7's T_c(8) = 6.0.
  The conversion treats E4's 64 random episodes as 8 complete groups and assumes b roughly
  constant over the steps E4 compared.
- **Outcome (E7, preregistered H4):** T_c(8) = 6.0 [5.0, 7.7] steps (pooled, mid drift), not
  15–26. E4's horizon fails and is withdrawn; under the fixed-θ model the crossing comes about
  3× sooner.

### 10.5 Estimators
Given N i.i.d. groups with vectors x_g (x = Δ^R or G^ep):
- **Squared systematic part, U-statistic.** U = (‖Σ_g x_g‖² − Σ_g ‖x_g‖²)/(N(N−1)), the
  mean of ⟨x_g, x_h⟩ over ordered pairs g ≠ h. It is unbiased for ‖E x‖². Its variance is
  4ζ₁(N−2)/(N(N−1)) + 2ζ₂/(N(N−1)), with ζ₁ = bᵀΣb and ζ₂ = tr Σ² + 2bᵀΣb
  (Hoeffding 1948).
  - **Cross-products between independent batches** are the same estimator, restricted to
    between-batch pairs: E⟨Δ_{B₁}, Δ_{B₂}⟩ = ‖b‖² for any two disjoint batches, of any
    sizes.
  - That gives a **one-inner-product diagnostic** any framework can log: the storage
    discrepancy on two disjoint minibatches, and their dot product.
  - It is the analogue, for a *difference* of objectives, of McCandlish et al.'s
    two-batch-size estimator of ‖G‖² for the gradient noise scale (arXiv 1812.06162).
- **Trace of the covariance.** tr Σ is estimated by (Σ‖x_g‖² − ‖Σx_g‖²/N)/(N−1).
- **Cross terms.** ⟨b, μ⟩ and ⟨b_R, b_R'⟩ come from cross U-statistics, using
  Σ_{g≠h} ⟨x_g, y_h⟩. They split b into a component along μ (an effective learning-rate
  change) and an orthogonal remainder (a change of direction).
- **What overlapping subsets would do.** Overlapping batches share groups, so their
  discrepancies are correlated through the shared terms. Only disjoint batches, or the
  U-statistic's distinct pairs, give unbiased cross-products.
- **Zero-advantage groups.** Groups in which every reward is equal contribute exactly
  zero to every vector. With a fraction p of informative groups, b and μ scale by p and
  tr Σ by about p. So n* counted in all groups is about n*_informative / p.
- **Validation of the scaling model.** Under the model, the between-batch cross-product
  has the same expectation at every n. E7 checks this at several n, using disjoint batches
  only.
