# Turn rows bias GSPO's gradient: batch size does not remove the bias, but it decorrelates across online steps

**Technical note.** GPT-2 124M on a toy multi-turn game. E7: fixed
policy, fixed-data gradients. E8: three short paired online runs. Not a task-performance result.

## Claim
Step-wise agent RL frameworks store one episode as one row per turn. GSPO computes its
length-normalised sequence ratio per *row*, so turn rows silently change GSPO's ratio unit from
the episode to the turn. Earlier replays (E4, E6) found the resulting per-minibatch gradient
difference *below* minibatch sampling noise. That does not make it harmless. Here we split the
difference into a systematic part that no batch size removes and a part that averages out:

- the systematic part is real, in two independent rollout pools (z = 7.4 and 6.9);
- it equals the gradient's own sampling noise at **n\* = 59 groups of 8 episodes
  [95% CI 50, 74]**, about 475 episodes per step;
- above that batch size, turn rows change the update by more than sampling noise does. At 512
  groups the model puts the discrepancy at about 3× the noise in norm (ρ = 2.97; an
  extrapolation from the cross-validated model, since the largest batch observed directly is
  256 groups);
- **online, the systematic part decorrelates across steps (E8).** Per step it is about as
  large as at fixed θ. The inner product of consecutive steps' discrepancies is 0.80 ± 0.14
  (0.65 of E7's ‖b‖²); of steps 16 apart, −0.10 ± 0.14. It still persists, but only marginally (z = 1.68 against a
  threshold of 1.645). Summed over 8-group steps, its expected horizon to reach the summed noise
  is **T\* = 69 steps [95% CI 31, ∞)**, at least about 4× E7's 7.4 at the lower limit. In the
  one observed trajectory the summed discrepancy exceeded the summed noise from step 15 to 29
  (one noisy path, not a test).
  n\* = 59 describes one update. It does not describe the effect accumulated over training with
  small steps.

The difference is a bug only if the episode unit is the intended objective, as in GSPO's own
definition of a sequence. Turn-level ratios chosen on purpose (SORL, arXiv 2511.20718; ATPO,
arXiv 2601.04767) are a different objective, not a bug.

## Decomposition
For a batch B of n complete GRPO groups and Δ_B = g_turn(B) − g_episode(B) (THEORY §10):

    E‖Δ_B‖² = ‖b‖² + tr Σ_Δ / n,     E‖g_B − E g‖² = tr Σ_G / n,     n* = tr Σ_G / ‖b‖².

b = E[Δ_B] is the systematic part. The test of b ≠ 0 needs no model: the inner product of the
discrepancies on two **disjoint** batches has expectation ‖b‖² at every n, so it stays flat in n
while the noise term falls like 1/n. This is McCandlish et al.'s gradient-noise-scale construction
(arXiv 1812.06162), applied to a difference of two objectives.

## Experiment (preregistered, `experiments/e7_batch_scaling/PROTOCOL.md`, commit b1c4f76)
- Two independent pools of 256 complete groups (2048 sampled multi-turn episodes each), fixed
  policy θ₀ + λu at a drift with a realistic clip rate (episode-unit clip fraction 0.207 and
  0.186; turn unit 0.274 and 0.248).
- Per-group gradients for the episode unit and five alternatives (turn; length-matched random
  partition; random cuts; 16-token blocks; per-token). Exact sums and per-group Gram matrices
  in fp64; a CountSketch for sub-batches. U-statistic for ‖b‖², delete-one-group jackknife,
  sign-flip null.
- Verdicts applied mechanically by `evaluate_protocol.py`, committed before any confirmatory
  analysis existed.

## Results (`runs/PROTOCOL_VERDICTS.md`)
| | pool A | pool B | pooled |
|---|---|---|---|
| systematic part, z | 7.4 | 6.9 | 10.2 |
| n\* (groups of 8) | 55 [43, 74] | 65 [51, 91] | **59 [50, 74]** |
| T_c(8), steps until the accumulated difference ≥ accumulated noise | 5.4 [4.2, 7.7] | 6.7 [5.1, 9.8] | 6.0 [5.0, 7.7] |

- **Cross-pool prediction (H3, validated).** Each pool's three estimates predict the other
  pool's directly observed disjoint-batch curves at n = 1 … 64 with nothing fitted: 1 of 21 and
  0 of 21 checks miss by more than 2 SE. Pooled, ⟨Δ_B, Δ_B′⟩ stays at 1.1–1.3 from n = 2 to 256
  while the noise term falls from 37 to 0.19 (figure:
  `runs/confB_mid/discrepancy_vs_batch_predicted_from_confA.png`).
- **Where the cuts fall barely matters (H5).** A partition with the same segment lengths at
  random places gives nearly the same b: ‖b_turn − b_perm‖²/‖b_turn‖² = 0.07 [0.04, 0.10]. Random
  cuts (n\* = 80) and 16-token blocks (n\* = 85) behave alike. Any chunking of an episode into
  shorter rows (turns, compaction segments, length limits) is in scope.
- **What b does (H6).** b's component along the episode gradient μ is κμ with
  κ = ⟨b, μ⟩/‖μ‖² = 0.32 [0.25, 0.39]: the turn-row gradient's component along μ is about 32%
  larger than the episode gradient's.
  With cos(b, μ) = 0.67 that component is 45% of ‖b‖²; the other 55% changes the direction,
  and alone it equals the noise at n\*_⊥ = 108 [87, 144] groups (exploratory, not preregistered).
- **A negative result: E4's horizon is withdrawn (H4 fails).** E4 predicted, from fixed-data
  cosines, that the difference overtakes accumulated noise after 15–26 steps of 8 groups. E7
  gives 6.0 [5.0, 7.7]. Under the fixed-θ model the crossing comes about 3× sooner than E4
  said. Online (E8) it comes later: T_cross = 53.5 [23.8, ∞). That interval overlaps 15–26, but
  the preregistered rule promotes the figure only if E7 also agrees, so 15–26 stays withdrawn.
- **Gates.** The correction (one detached episode statistic rebuilt from episode ids) gives the
  episode credit in real arithmetic; in fp32 its credit differs by ≤ 1.4e-6 relative in every
  group, and its parameter gradient by ≤ 9.5e-7. All four preregistered gates pass.

## Online (E8, preregistered, `experiments/e8_online/RESULTS.md`)
Three paired runs from the same start and seeds. Each iteration samples 16 groups and takes
two Adam steps of 8 groups. The second step is off-policy by one step, and there the unit
matters. Arms: **episode** (32 iterations), **turn** (16), and **recon** (3), which is turn rows
plus the correction.

| per 8-group step | episode arm | turn arm | E7, fixed θ |
|---|---|---|---|
| clip fraction (episode unit) | 0.125 | 0.149 | 0.196 |
| ‖Δ_t‖² (mean) | 2.72 | 2.24 | 2.98 |
| noise ‖ξ_t‖² (mean) | 11.3 | 11.8 | 9.18 |
| alignment U_Δ = mean ⟨Δ_s, Δ_t⟩, s ≠ t | 0.163 ± 0.097 (z 1.68) | −0.006 ± 0.058 | ‖b‖² = 1.24 |
| T\* = noise/alignment (steps) | 69 [31, ∞) | ∞ [110, ∞) | 7.4 [6.2, 9.2] |
| T_cross (steps) | 53.5 [23.8, ∞) | ∞ [90, ∞) | 6.0 [5.0, 7.7] |

- **E8-H1 (persistence):** confirmed, marginally. The interval treats iterations as
  exchangeable, but adjacent ones are correlated (lag-1 ⟨Δ_s, Δ_{s+1}⟩ = 0.80 ± 0.14; lag 16:
  −0.10 ± 0.14), so z is approximate. Control (the same statistic for the noise): passes.
- **E8-H3 (vs E7):** the online horizons are longer (T\* about 9× at the point estimate, at
  least about 4× at the 95% lower limit), and their intervals do not overlap E7's. A design difference, not a tested cause: E7 applies one drift (one Adam step) to every
  group, while online each step's drift is a fresh Adam step. If b depends on the drift
  direction, that would lower its alignment across steps.
- **The observed trajectory (one path, no test):** the accumulated ‖ΣΔ‖² exceeded the
  accumulated ‖Σξ‖² from iteration 15 to 29 (ratio 1.02–1.62), then 0.98, 1.03 and 0.69 at
  30–32. It includes the per-step variance, so it is not an estimate of T\*.
- **Turn arm:** no persistent part over 16 iterations (z −0.10). Exploratory: the episode arm's
  first 16 iterations give z 1.40, so over the same horizon the two arms cannot be told apart.
- **Correction end to end (recon arm):**
  - Its credit equals the episode credit to ≤ 7.0e-7 relative in every group, and verl's
    patched statistic reproduces the episode statistic to 1.0e-10.
  - Rollouts match the episode arm's at iteration 0. They diverge after one update that left a
    rounding-level parameter difference (1.35e-6 on a fingerprint of 6.2e4), so the
    preregistered parameter check after 3 iterations is not applicable.
  - That check's 1e-5 norm-relative threshold was too loose to be informative: the difference
    was 0.39 of the distance moved.

## What a practitioner can do
- **Diagnose:** log the storage discrepancy on two disjoint minibatches and their inner
  product. Its running mean estimates ‖b‖²; compare it with ‖g_B − g_B′‖²/2 at your batch size.
  To see what accumulates over training, also log ⟨Δ_s, Δ_t⟩ across steps, as E8 does: in our run
  consecutive steps had mean cosine 0.29, and steps 16 apart about 0.
- **Fix, if the episode unit is intended:** compute GSPO's statistic per episode (Σδ and token
  count, combined across rows by a scatter-add or all-reduce). This restores the episode
  objective exactly in real arithmetic. The verl patch in `correction/` has 127 tests against
  verl's code but is not run end to end inside verl.

## Limits
- GPT-2 124M; one toy game whose actions are mostly a single number; complete groups of 8.
- E7 uses one drift direction at fixed θ. E8 is one short trajectory per arm with approximate
  intervals.
- n\* depends on the model, task, clip range and drift. It is not a production estimate, and the
  512-group comparison only places this setting's n\* against batch sizes teams use.
- E7's secondary runs: high drift (confA_high) completed after this version and is not yet
  reported; low drift (confA_low) was interrupted; the second context format (confC) was not
  started.
- No claim about final task performance.

## Reproduce
    python reproduce.py      # mechanism, the 127 correction tests, every committed E7/E8 analysis recomputed

The raw per-group gradients (3.8 GB per pool) are not committed; `e7.py` regenerates them from
the committed rollouts (`data/confA.jsonl`, `data/confB.jsonl`) in about 1.7 h per pool on 4 CPU cores.
