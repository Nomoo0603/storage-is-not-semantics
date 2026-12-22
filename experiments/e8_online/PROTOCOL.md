# E8 protocol: paired online GSPO, episode vs turn vs corrected ratio unit

Status: **preregistered.** The learning rate comes from the E7 pilot calibration and the
iteration counts from the E8 smoke tests (section "Smoke tests"); both were fixed before this
file was committed. The commit precedes every E8 run below; `chain_conf.sh` refuses to start
E8 until this file is committed and unmodified, and logs the commit id.

## Question
E4 measured a turn-vs-episode gradient difference on fixed data, and predicted from three
pairwise cosines that it would exceed accumulated sampling noise after about 15–26 steps of
8 groups. E7 measures the systematic part b at fixed θ. Neither observes a training run.
**Along an actual online trajectory, where θ and the data change every step, does the
discrepancy keep a systematic part that accumulates faster than noise, and after how many
steps?**

Second, the correction is run end to end in our own trainer: rollout-time episode ids →
turn rows → episode statistic rebuilt from the ids. verl's patched `compute_episode_log_ratio`
is called on the same rows and ids, and its result is compared.

## Setup (`e8_online.py`)
- GPT-2 124M; E4's secret-number game, full-history context; sampler bf16 at temperature 0.7.
- Iteration t: the current policy samples 16 complete groups × 8 episodes (seeds fixed by
  (t, group, index), shared by all arms: common random numbers). Old log-probs: fp32
  recompute at θ_t, in-process. Two minibatches of 8 complete groups, one epoch:
  - minibatch 0 is on-policy: current and old log-probs are asserted bitwise equal, so every
    ratio is 1 and all units give the same gradient;
  - minibatch 1 is one Adam step off-policy.
- Adam (torch defaults), gradient-norm clipping 1.0 on every step; state warmed on E7's drift
  pool (32 groups, lr 0) before iteration 0. **Learning rate 3e-7** (E7's mid λ: θ₀ + λu is
  exactly an Adam step at lr λ, and λ = 3e-7 gave an episode-unit clip fraction of 0.199 on the
  pilot pool). Gradient clipping at 1.0 can shorten a step, so the observed minibatch-1 clip
  fraction is reported, and labelled out-of-band if outside [0.05, 0.30].
- Loss: E4's GSPO surrogate (ε = 3e-4 / 4e-4), per-episode token mean, mean over episodes.
- **Arms:** `episode` (update with the episode unit); `turn` (update with the turn unit);
  `recon` (turn rows plus the correction; reproduces the episode arm in real arithmetic, and up
  to fp32 summation order in practice: see the criteria below).
- **Measurements at minibatch 1, every iteration, every arm:**
  Δ_t = g_turn − g_episode (counterfactual: same data, same θ); ξ_t = half-difference of the
  episode gradient over groups 1–4 and 5–8, whose covariance is the sampling covariance of the
  8-group minibatch gradient. Exact norms, exact running sums, CountSketch (K = 2^17).

## Estimands (`analyze_e8.py`, committed with this protocol)
- U_Δ = mean over s ≠ t of ⟨Δ_s, Δ_t⟩ (exact from sums and norms); jackknife SE over
  iterations. Under the fixed-θ model it equals ‖b‖²; along a trajectory it is the average
  alignment of the systematic parts at different steps.
- V = mean ‖ξ_t‖² (= tr Σ_G/8), m = mean ‖Δ_t‖². Two horizons (THEORY §10.4):
  - **T* = V/U_Δ steps** (n* = 8T* groups): where the accumulated *systematic* part equals the
    accumulated noise;
  - **T_cross = 1 + (V − m)/U_Δ steps**: where the expected *whole* accumulated discrepancy,
    E‖Σ_{t≤T}Δ_t‖² = T²U_Δ + T(m − U_Δ), equals the expected accumulated noise TV. This is
    the quantity E4's 15–26 steps described.
  Intervals: delete-one-iteration jackknife on U_Δ/V and on U_Δ/(V − m), inverted.
- A "step" here is one off-policy minibatch (minibatch 1 of an iteration). Minibatch 0 is on
  policy, where every unit gives the same gradient (Δ = 0), so it adds nothing to the sums.
- Control: U_ξ (expectation 0).
- Descriptive: the observed curves ‖Σ_{t≤T}Δ_t‖² and ‖Σ_{t≤T}ξ_t‖², the first crossing, and
  ⟨Δ_s, Δ_t⟩ by lag |s − t|.

## Hypotheses (before any E8 run except the smoke test)
- **E8-H1 (persistence).** In the episode arm, U_Δ > 0 with z > 1.645: the systematic part
  survives changes of θ and data along the trajectory.
- **E8-H2 (E4's prediction).** *Consistent* if the episode arm's 95% interval for T_cross
  overlaps [15, 26] steps; *fails* otherwise. The prediction is promoted only if consistent here
  and E7's H4 (on T_c at 8 groups) is also consistent. (An earlier draft compared [15, 26] with
  T*; that conversion was wrong and was corrected before any E8 run, commit a299bb1.)
- **E8-H3 (agreement with E7).** Descriptive: T* and T_cross online against E7's n*/8 and
  T_c(8) at the same λ (fixed θ).
- **Control.** |U_ξ| ≤ 1.96 SE in each arm; otherwise the interval procedure is not trusted
  and E8-H1/H2 are reported as unresolved.
- **Correction, end to end.** Criteria for the recon arm (3 iterations) against the episode
  arm's first 3 iterations:
  1. in every minibatch-1 group, the correction's credit equals the episode credit to a
     relative difference ≤ 1e-5 (asserted during the run; the run stops otherwise);
  2. verl's patched `compute_episode_log_ratio`, fed the turn rows and the rollout-time episode
     ids, reproduces the directly computed episode statistic to max |diff| ≤ 1e-6;
  3. the rollouts of both arms are identical token for token (common seeds) at every compared
     iteration, and the parameters after 3 iterations differ by a relative L2 difference
     ≤ 1e-5. Bitwise equality is reported, not required: the two credits differ by fp32
     summation order (E7 gate 2). If the rollouts diverge (a token flips because the bf16
     sampler sees slightly different weights), criterion 3 is reported as not applicable from
     that iteration on, and that is reported as a floating-point effect, not a failure.
- **Turn arm.** Reported descriptively against the episode arm: reward, clip fractions, its own
  U_Δ and T*, and the parameter distance between the arms. No claim about final task
  performance: the learning rate is set for realistic clipping, and policy improvement over
  this many steps is expected to be within noise.

## Limits stated in advance
- One trajectory per arm. The jackknife treats iterations as exchangeable; they are not
  independent (θ carries over), so the interval is approximate.
- Small model, one task, short horizon. This tests whether the fixed-data prediction survives
  direct observation in this setting. It does not measure production-scale degradation.

## Runs and stopping
In order, after E7's primary runs: **episode arm 32 iterations; recon arm 3 iterations; turn
arm 16 iterations** (`chain_conf.sh`). Each once. No arm is rerun or extended after its
results are read; anything added later is labelled exploratory. An arm interrupted by a
machine restart before it finishes has no checkpoint and is restarted from iteration 0 (its
partial results are not read); this is recorded in the deviation log.

Why 32 and 16: 32 iterations give 32·31 ordered pairs for U_Δ. If U_Δ is near E7's pilot
value at the smoke test's clip level, z is well above 1.645, and the observed curves reach past
both T_cross (pilot T_c(8) ≈ 7) and E4's 15–26. The turn arm is descriptive and gets half.
Cost: about 4 minutes per iteration, so about 2.2 h, 0.3 h and 1.1 h.

## Smoke tests (exploratory; read before this protocol was finalised)
- `runs/smoke_recon` (recon arm, 4 groups per iteration, 1 iteration, lr 3e-7): correction
  credit rel. difference 6.3e-8 (assert ≤ 1e-5 held), verl's statistic max |diff| 5.3e-11,
  minibatch-0 on-policy assertion held. It exposed a measurement bug: per-iteration norms were
  fp32, and torch's fp32 `.norm()` over 124M elements is off by ~1.5% on this CPU
  (accumulated norm 0.8783 vs per-step norm 0.8724 after one step). Fixed to fp64 before any
  protocol run (E4/E6 already used fp64; E7's Gram is fp64).
- `runs/smoke_episode16` (episode arm, the protocol's 16 groups, 1 iteration, lr 3e-7):
  minibatch-1 clip fraction 0.106 (episode) / 0.184 (turn), inside the band, so lr was not
  changed; ‖Δ‖ = 1.56, ‖ξ‖ = 3.41 (per-step ρ² ≈ 0.21); 236 s per iteration (150 s of it
  rollouts with 3 workers); main-process peak RSS 11.5 GB.
- The minibatch-1 clip fraction online (0.106) is lower than E7's at the same λ (0.199): the
  online step is taken from one 8-group minibatch with gradient clipping at 1.0, not from the
  drift pool. E8-H3 compares with E7 at the same λ and reports E7's other drift levels too.

## Deviation log
- **2026-12-19, container restart during the episode arm.** The arm started at 04:58:30 UTC; its
  last write was at 05:12 UTC, after 3 of 32 iterations, when the container restarted (found at
  18:30 UTC, uptime from 18:26). As specified under "Runs and stopping", the arm is restarted from
  iteration 0 with the same code, seeds and settings. The partial log is kept in
  `runs/aborted_episode_restart_20261219/log.jsonl` (binaries deleted) and is not used. Disclosure:
  while monitoring before the restart, the progress fields of iteration 1 (clip fractions and
  per-step norms) were viewed; no E8 estimand was computed from them.
- **2026-12-21, E8-H3 against E7's mid drift only.** The protocol says E8-H3 also reports E7's
  other drift levels. None is reported in this release (see the deviation log of
  `experiments/e7_batch_scaling/PROTOCOL.md`); E8-H3 compares with E7's mid drift, the same λ.
