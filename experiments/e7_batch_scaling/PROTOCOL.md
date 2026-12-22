# E7 protocol: does the storage discrepancy shrink like sampling noise?

Status: **preregistered.** The values below that come from the exploratory pilot were filled in
after the pilot was analysed (section "Pilot"). The commit of this file precedes every
confirmatory gradient computation; `chain_conf.sh` refuses to start a gradient pass until this
file is committed and unmodified, and logs the commit id. Only rollouts (no gradients) of
confA/confB were collected before this commit. That collection was interrupted once by a
container restart (2026-12-19, at 394 of 2048 confA episodes) and resumed from the file.

## Question
E4 and E6 found that storing turns as rows changes the per-minibatch GSPO gradient by less
than the minibatch's sampling noise. That does not make it harmless. Write the discrepancy on
a batch B of n complete GRPO groups as

  Δ_B = g_turn(B) − g_episode(B),   E‖Δ_B‖² = ‖b‖² + tr Cov(Δ_B) = ‖b‖² + tr Σ_Δ / n,

with b = E[Δ_B] the systematic part (THEORY §10). Sampling noise of the gradient itself has
E‖g_B − E g‖² = tr Σ_G / n. If b ≠ 0, the discrepancy-to-noise ratio grows linearly with n:

  ρ(n)² = n ‖b‖²/tr Σ_G + tr Σ_Δ/tr Σ_G,

and the systematic part equals the sampling noise at n* = tr Σ_G / ‖b‖² groups. Under a
fixed-θ approximation, n* is also the number of groups processed (batch × steps) after which
the accumulated systematic part equals the accumulated noise (THEORY §10.4).

**Core question.** Does the turn-vs-episode discrepancy vanish at the rate of sampling noise
(b ≈ 0, ρ flat in n), or does a systematic part persist (ρ² rising linearly in n), and if so,
where is n* relative to the batch sizes production GSPO runs use?

**What b = 0 would require.** The clip is asymmetric (ε = 3e-4 / 4e-4) and drift is correlated
with the advantage (the policy moved toward high-advantage episodes), so there is no symmetry
that makes b vanish for the turn unit. b = 0 identically only for the correction, whose credit
is the episode credit. The informative question is the size of n*, not b ≠ 0.

**Scope.** GPT-2 (124M) on E4's secret-number game, fixed θ at controlled drift, sequence-level
GSPO with E4's aggregation (per-episode token mean, then mean over episodes,
seq-mean-token-mean). One task family (two context representations). This is mechanism-level
evidence. It does not say what n* is for production models or tasks.

## Prior art (checked before the design; NOVELTY.md rows 21–25)
- The estimator is McCandlish et al.'s gradient-noise-scale construction (arXiv 1812.06162)
  applied to the discrepancy vector b instead of the gradient; the between-batch cross-product is
  the U-statistic form of their two-batch-size estimator (Hoeffding 1948).
- PPO is not batch-size invariant (Hilton, Cobbe, Schulman, arXiv 2110.00641); surrogate-gradient
  bias accumulates over minibatch updates (arXiv 2602.03386). Neither measures a
  representation-induced discrepancy.
- Turn-level importance sampling is proposed deliberately for long-horizon agents (SORL,
  arXiv 2511.20718). E7 does not evaluate SORL.
- No paper found that measures how a storage-unit discrepancy scales with batch size. A short
  search is not proof of novelty; the claim is limited to "not found".

## Data (fixed now)
- **Rollouts:** `collect.py`, E4's game and sampler (GPT-2 bf16, temperature 0.7, at most 5
  turns, 48 tokens per turn). Groups of 8 episodes; each group's secret is i.i.d. uniform on
  1..10 from its own seed; every pool has its own seed base, so pools are independent.
  Nothing is filtered; zero-advantage groups stay in (they contribute exactly zero).
- **Pools:**

  | pool | mode | groups | role |
  |---|---|---|---|
  | pilot | full | 128 | exploratory: calibration, cost, sizing (already analysed) |
  | drift | full | 64 | drift direction only; never evaluated |
  | confA | full | 256 | confirmatory (mid: all 256; low and high: the first 128) |
  | confB | full | 256 | confirmatory, independent replicate |
  | confC | compact | 128 | confirmatory (secondary), second context representation |

- **Old policy:** θ₀, fp32 recompute in the same process, per group, right before the group's
  pass at θ(λ) (a cross-process cache differed by up to 1.2e-4 in log-prob and failed gate 1;
  kept in `runs/gate_theta0_stale_cache`). The drift calibration below used such a cache; at
  the λ used here that changes clip fractions negligibly, and the confirmatory runs report
  their own clip fractions.
- **Zero-advantage groups** (all 8 rewards equal) have every credit exactly 0, for every unit.
  Their backward passes are skipped and their vectors set to 0 (asserted). They stay in N.
- **Drift:** θ(λ) = θ₀ + λu, u = one Adam step (torch defaults, no gradient clipping) after 4
  warm-up minibatches at lr 0, all on the drift pool (`drift.py`). Adam's step is linear in lr
  given its state, so θ(λ) is exactly the Adam step at lr λ, along one fixed direction,
  independent of every evaluation pool.
- **Drift levels** (from the pilot calibration, `runs/calibration_pilot.json`; the rule: the
  calibrated λ whose pilot episode-unit clip fraction over all tokens is closest to the target):

  | level | target clip | λ | pilot clip (episode unit, all tokens) | turn unit |
  |---|---|---|---|---|
  | low | 0.10 | 1.5e-7 | 0.086 | 0.169 |
  | mid | 0.20 | 3e-7 | 0.199 | 0.254 |
  | high | 0.28 | 5e-7 | 0.276 | 0.300 |

  (Calibrated λ: 5e-8, 1e-7, 1.5e-7, 2e-7, 3e-7, 5e-7, 7e-7, 1e-6, 1.5e-6, 2e-6, on all 128
  pilot groups; `runs/calibration_pilot*.json`.)

  The clip fraction is E4/verl's: zeroed tokens of the episode unit over all action tokens. A
  confirmatory run whose own clip fraction leaves [0.05, 0.30] is reported and labelled
  out-of-band, not dropped.

## Per-group vectors (`e7.py`)
For each group g, at θ(λ): X_g = G_g (episode-unit gradient) and Δ^R_g = G^R_g − G_g for
R ∈ {turn, perm, random, fixed16, token}:
- **turn:** one ratio per model turn (step-wise storage).
- **perm:** length-matched random partition: the episode's own turn lengths in a random order
  (seeded per episode). Same segment-length multiset as turn; boundaries fall at turn
  boundaries only by coincidence (e.g. equal turn lengths, one-turn episodes).
- **random:** n_turns − 1 cuts at uniform random token positions (E4's random unit).
- **fixed16:** blocks of 16 tokens. **token:** one ratio per token (positive control).
- **correction (recon):** turn rows with the episode statistic rebuilt from stored episode
  ids. Its credit equals the episode credit in real arithmetic (gate 2 bounds the fp32
  difference), so b_recon = 0 in real arithmetic; no gradient is computed for it beyond the
  2-group floating-point check.

Exact running sums Σ_g X_g (fp32) and exact per-group Gram matrices (fp64 dot products) are
kept; cross-group inner products use a CountSketch (K = 2^17, ±1 signs, unbiased).

## Estimands and estimators (`analyze_e7.py`, committed before this protocol)
Per unit R, with N groups: U_RR = (‖S_R‖² − Σ_g‖Δ^R_g‖²)/(N(N−1)) (unbiased for ‖b_R‖²),
tr Σ̂ = (Σ_g‖x_g‖² − ‖S‖²/N)/(N−1).
- **θ_R = U_RR / tr Σ̂_G = 1/n*_R** (primary), with a delete-one-group jackknife SE; 95%
  interval for n* by inverting the interval for θ.
- β² = ‖b‖²/‖μ‖², κ = ⟨b, μ⟩/‖μ‖² (an effective learning-rate change), cos(b, μ),
  tr Σ_Δ/tr Σ_G.
- **Boundary placement:** ‖b_turn − b_perm‖²/‖b_turn‖² and (‖b_turn − b_perm‖²)/tr Σ_G.
- **Direct observation:** one fixed random partition of the pool into disjoint batches of
  n = 1, 2, 4, … groups, paired (2i, 2i+1), each batch in exactly one pair: mean ‖Δ_B‖²,
  mean ⟨Δ_B, Δ_B'⟩, mean ‖g_B − g_B'‖²/2, ρ²_obs(n), with SEs over independent pairs.
- **Cross-pool prediction:** the confA estimates (‖b‖², tr Σ_Δ, tr Σ_G with jackknife SEs)
  predict confB's direct-observation curve at every n, and vice versa; a check passes if
  |observed − predicted| ≤ 2·√(SE_obs² + SE_pred²).
- **Pooled:** confA and confB share θ and the data distribution, so they share b; the pooled
  analysis concatenates their groups (exact pooled sums).

## Hypotheses, thresholds and decisions (written before any confirmatory gradient)
Primary condition: **mid drift, full mode, confA and confB.**

- **H1 — a systematic part exists (turn).** Detected in a pool if z = θ̂_turn/SE > 1.645
  (one-sided 5%). *Confirmed* if detected in both confA and confB; *not confirmed* if in
  neither; *mixed* otherwise.
- **H2 — where n* is (primary).** From the pooled confA+confB mid analysis:
  - *within production batch sizes* if the upper 95% limit of n*_turn ≤ 512 groups;
  - *beyond production batch sizes* if the lower limit > 512 groups;
  - *unresolved* otherwise.
  512 groups is the upper end of production GSPO batches (64–512 prompts per step). Per-pool
  classifications are reported alongside. The label compares this setting's n* with batch
  sizes teams use; it does not say what n* is for a production model or task.
- **H3 — the scaling model predicts independent data.** Cross-pool predictions confA→confB and
  confB→confA over all n with ≥ 2 independent pairs, three checks per n (‖Δ_B‖²,
  ⟨Δ_B, Δ_B'⟩, ‖g_B − g_B'‖²/2). *Validated* if at most 10% of the checks fail in each
  direction (about 5% are expected to fail by chance at 2 SE). Extrapolation of ρ(n) beyond
  the largest directly observed n (N/2 groups) is reported only if H3 is validated, and is
  labelled as extrapolation.
- **H4 — E4's accumulation prediction.** E4's exploratory horizon of 15–26 steps at about 8
  groups per step is the step at which the *whole* accumulated discrepancy (systematic part
  plus its own fluctuation) reaches the accumulated noise. Under the fixed-θ model that step is
  T_c(n) = (tr Σ_G − tr Σ_Δ)/(n‖b‖²) = (n* − n_×)/n with n_× = tr Σ_Δ/‖b‖² (THEORY §10.4;
  E4's 64 random episodes are treated as 8 groups). *Consistent* if the pooled mid 95%
  interval for T_c(8) overlaps [15, 26]; *fails* otherwise. (An earlier draft of this file
  compared n* with [120, 210]; that conversion ignored the Δ-variance term and was corrected
  before any confirmatory gradient, commit a299bb1.) Whether steps really accumulate along a
  trajectory is E8's question, not E7's.
- **H5 — boundary placement vs segment lengths.** *Semantic placement contributes* if the lower
  95% limit of ‖b_turn − b_perm‖²/tr Σ_G is > 0 **and** ‖b_turn − b_perm‖²/‖b_turn‖² ≥ 0.25;
  *explained by segment lengths* if the upper 95% limit of ‖b_turn − b_perm‖²/‖b_turn‖² is
  < 0.25; *unresolved* otherwise. θ_random and θ_fixed16 against θ_turn are reported.
- **H6 — what b does (descriptive).** κ and cos(b, μ) with intervals: a b mostly along μ is an
  effective learning-rate change; the orthogonal remainder is a change of direction.
- **Secondary (descriptive, with the same H1/H2 rules applied per run):** low and high drift on
  confA; mid drift on confC (compact). No prior on the direction of the drift dependence
  (E4 and E6 saw the discrepancy saturate once both units clip).
- **Controls:** token unit (positive: must be detected wherever turn is); the correction
  (b = 0 in real arithmetic, fp32 difference bounded by gate 2); sign-flip null of the
  interval procedure (reported; the pilot found it conservative, see below).

## Gates (a failure withholds every result until explained)
1. θ₀ identity: at θ₀ every Δ^R vanishes in real arithmetic. In fp32 on this CPU, repeated
   forwards are not always bitwise identical (the pilot gate found a relative credit
   difference D_c = ‖c_R − c_episode‖/‖c_episode‖ ≈ 4e-7 and ‖Δ‖²/‖G‖² ≈ 1e-13 in one of two
   groups, `runs/gate_theta0_warm`, run before this protocol), so the gate is: for every unit,
   ‖Δ^R‖²/‖G‖² ≤ 1e-9 and D_c ≤ 1e-6 at θ₀ (passed by that run). The earlier
   gate run with a stale cross-process cache of old log-probs failed and is kept
   (`runs/gate_theta0_stale_cache`); old log-probs are now computed in the same process.
2. Correction credit equal to the episode credit in every group of every run: exact in real
   arithmetic; in fp32 the two differ only by summation order (row sums, then episode sums),
   so the gate is a relative credit difference ≤ 1e-5 in every group. The number of groups in
   which they are bitwise equal is reported, and the 2-group parameter-gradient check reports
   the floating-point difference of the resulting gradients.
3. Decomposition: the gradient of one joint minibatch of 4 complete groups equals the mean of
   their per-group gradients, relative difference ≤ 1e-4 (`gate_decomp.py`).
4. Sketch fidelity: |sketched/exact − 1| for ‖S_X‖² ≤ 0.05 for every vector, per run.

**Flags (reported, not invalidating):** jackknife largest single-group share of variance
> 0.5 (fragile); sign-flip null rate outside [0, 0.10].

## Run order and stopping
Runs are executed in this order (`chain_conf.sh`); each once; no run is repeated or dropped
after its results are seen. If compute runs out, the remaining runs are reported as not run.
1. confA mid; 2. confB mid; 3. pooled and cross-pool analysis; 4. E8 (its own protocol,
`experiments/e8_online/PROTOCOL.md`); 5. confA high; 6. confA low; 7. confC mid; each
secondary run is analysed with the same script as soon as it finishes.
A pass interrupted by a machine restart resumes from its last checkpoint (`e7.resume_state`,
`test_resume.py`); that is a continuation, not a repeat. Anything added after the confirmatory
results are read is labelled exploratory.

## Pilot (exploratory; read before this protocol was finalised)
`runs/pilot_mid` (128 pilot groups, mid λ, 106 informative; commit 8c7000d). Read before the
values above were fixed. **Not confirmatory evidence.**
- Gates: θ₀ (`runs/gate_theta0_warm`, gate 1 as worded above) passed; decomposition (gate 3)
  5.8e-8 (episode) and 4.4e-8 (turn); correction credit rel. difference ≤ 8.0e-7 in every group
  (bitwise equal only in the 22 zero-advantage groups); fp parameter-gradient rel. difference
  9.7e-7; sketch |S|² errors ≤ 0.02; largest jackknife influence share 0.08; sign-flip null
  rate 0.010 (z sd 0.70: the interval is conservative under b = 0).
- Turn: θ = 1/n* = 0.0157 ± 0.0030 (z 5.2), n* = 64 groups [46, 102]; β² 0.26, κ 0.36,
  cos(b, μ) 0.69, tr Σ_Δ/tr Σ_G 0.17. T_c(8) = 6.6 [4.6, 11.3].
- Length-matched partition (perm) ≈ turn: ‖b_turn − b_perm‖²/‖b_turn‖² = 0.09 ± 0.03.
- Direct observation: mean ⟨Δ_B, Δ_B'⟩ between disjoint batches 1.2–1.4 at every n from 1 to
  64, while mean ‖g_B − g_B'‖²/2 falls from 84 to 1.0.
- Cost: 30 s per informative group (6 backward passes, unbatched; batching all vectors in one
  pass was OOM-killed), peak RSS 13.5 GB; nothing runs alongside a pass.
- **Sizing.** At N = 256 per pool the projected SE of θ_turn is ≈ 0.0022 (√(128/256) scaling,
  conservative for a U-statistic), so H1 and H2 are decidable per pool if θ is near the pilot
  value, and H2's 512-group threshold (θ = 0.002) is far from the pilot interval. N = 256 also
  gives direct observation up to n = 128 per pool (one pair) and 256 pooled. The secondary
  drift levels use 128 groups (the pilot's size, which already gave z 5.2).
- What the pilot did **not** change: every threshold in "Hypotheses" was written before it.
  H4 was rewritten from n* to T_c(8) before the pilot was analysed (commit a299bb1, 06:30;
  pilot analysis 07:05), because the original conversion was wrong.

## Deviation log
- **2026-12-21, secondary runs not reported in the first release.** Of the three secondary runs,
  confA_high completed after the technical note and paper were drafted; it is not committed and
  not reported in this release. confA_low was interrupted and not restarted. confC_mid was not
  started. `evaluate_protocol.py` reads only the runs present in its directory, and
  `reproduce.py` gives it only committed runs, so `runs/PROTOCOL_VERDICTS.md` lists all three as
  "Not run (yet)". The completed run is not dropped: it is to be reported, whatever its result,
  when it is added.
