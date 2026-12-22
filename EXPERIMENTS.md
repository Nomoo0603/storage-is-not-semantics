# Experiments

Each experiment carries an evidence label:
- *proof*;
- *constructed example*;
- *synthetic demonstration* (toy model);
- *framework reproduction* (real framework code, synthetic inputs);
- *real-model evidence* (pretrained weights, real sampled trajectories);
- *training impact*.

Protocols were committed before their confirmatory runs. Raw outputs are in each
experiment's `results/` folder.

---

## E3: does segment-level GSPO still lose after fair calibration? (synthetic demonstration)

**Protocol:** `experiments/e3_calibration/PROTOCOL.md`, committed in 194f169 before any
tuning run. Code: `e3.py`, `run_e3.py`, `mechanism.py`.
**Raw outputs:** `results/{tune,tune_ext,eval,drift}.jsonl`, `selection.json`,
`E3_RESULTS.md`, `MECHANISM.md`.

**Why:** E1 reported segment GSPO 7.7% below episode GSPO (−0.0376 final reward, 20/20
seeds). E1 used a learning rate calibrated on the episode arm and the paper's clip range
in both arms.

**Design:**
- Equal-budget grid tuning of (lr, ε) per arm, on calibration seeds 100–102.
- One preregistered grid-edge extension (logged as a deviation).
- Paired evaluation on seeds 200–229 (n = 30).
- 867 runs in total (tune 384, tune_ext 123, eval 300, drift 60), plus 20 mechanism
  runs. Each is a 600-iteration tabular GSPO training run. An earlier version said 913,
  which does not reproduce from the result files.

**Commands:**
```bash
.venv/bin/python experiments/e3_calibration/run_e3.py tune
```
```bash
.venv/bin/python experiments/e3_calibration/run_e3.py tune_ext
```
```bash
.venv/bin/python experiments/e3_calibration/run_e3.py eval
```
```bash
.venv/bin/python experiments/e3_calibration/run_e3.py drift
```
```bash
.venv/bin/python experiments/e3_calibration/run_e3.py analyze
```
```bash
.venv/bin/python experiments/e3_calibration/mechanism.py
```

### Result (evaluation seeds, n = 30, paired)
| arm | config | final | AUC | tokens zeroed by clip |
|---|---|---|---|---|
| A, E1 episode | lr 0.002, paper ε | 0.4914 | 0.3147 | 14.1% |
| B, E1 segment | lr 0.002, paper ε | 0.4534 | 0.2984 | 19.5% |
| D, segment, ε matched to A's clip rate | lr 0.002, ε×1.5 | 0.4868 | 0.3133 | 13.3% |
| C, segment, ε tuned at E1's lr | lr 0.002, ε×16 | 0.5786 | 0.3556 | 0% |
| **A\*, episode, tuned** | lr 0.1, ε×64 | **0.9984** | **0.9660** | 0.5% |
| **E, segment, tuned** | lr 0.1, ε×64 | **0.9977** | **0.9622** | 1.1% |
| F-ep, episode, no clip | lr 0.1 | 0.9975 | 0.9665 | 0 |
| F-seg, segment, no clip | lr 0.1 | 0.9976 | 0.9666 | 0 |
| G, segmented storage + exact episode ratio | A\*'s config | 0.9982 | 0.9658 | 0.5% |
| H, token ratio (PPO/GRPO), tuned | lr 0.1, ε_h 0.8 | 0.9980 | 0.9667 | 0 |

**Read first: the primary endpoint has no power.** Adversarial review 1, S1-4, recomputed
and confirmed here from `tune*.jsonl`:
- Every tuned arm sits at the lr grid edge (0.1, after the one allowed extension), with
  final reward 0.997–0.998.
- An equivalence margin of ±0.01 cannot fail near a ceiling of 1.0.
- At lr 0.1 *with the paper's ε* (0.0004), both units already reach the ceiling on the
  calibration seeds: episode 0.9982, segment 1.0002. **So the learning rate alone closes
  E1's final-reward gap.** Retuning ε is not needed for that, and the final-reward test
  cannot tell C1 (clip-rate artefact) from C2 (unit does not matter).

**Primary contrast, as preregistered:** E − A* final reward is −0.0006, 95% CI
[−0.0016, +0.0004] (bootstrap [−0.0016, +0.0003]); p = 0.20, Holm p = 0.49. It meets
the preregistered equivalence criterion, but because of the ceiling this is
uninformative.

**The informative contrasts (AUC, the learning speed):**
- **E − A\* AUC: −0.0038 [−0.0047, −0.0029].** After tuning, segment GSPO still learns
  reliably slower, by 0.4%.
- At lr 0.1, segment AUC is below episode AUC by 0.004–0.006 at *every* finite ε in the
  calibration table. The gap closes only as ε → ∞, i.e. with no clip.
- F-seg − F-ep, final: +0.0001. Without clipping the unit makes no difference here.

**E1 replication and clip-rate matching:**
- B − A at E1's lr (E1 replicated on new seeds): final −0.0380 [−0.0388, −0.0372].
- D − A (segment, ε 1.5× wider so its zeroed-token rate matches A's), final:
  **−0.0046 [−0.0054, −0.0037]**. AUC: −0.0014 [−0.0016, −0.0012].
- **Matching the clip rate closes about 88% of the E1 gap. A residual of about 12%
  remains, and it is statistically reliable.**
- That residual is an underestimate: D clips *less* than A (13.3% vs 14.1% of tokens),
  and in this toy clipping always hurts.
- D's gradient still differs from the episode gradient (cos 0.95, relative discrepancy
  0.22). Matching the *rate* of clipping does not match *which* tokens are clipped.

**G vs A\*:**
- The rewards are bit-identical for the first 88–159 iterations in the seeds that
  diverge. 3 seeds never diverge.
- The largest final difference is 4.7e-3; the paired mean is −0.0002 [−0.0008, +0.0005].
- We read this as float summation-order rounding amplified by sampling. The gradient
  diagnostic gives cos = 1.0000 and relative discrepancy 0.0000.

**Drift sensitivity** (configs not retuned, 10 seeds): E − A* final is −0.0001 at M = 2
and −0.0012 [−0.0035, +0.0010] at M = 8.

**Mechanism (`MECHANISM.md`): weaker than first reported (review S2-3).**
- The segment-unit variance "fit" is close to an identity: the within-turn ICC is
  estimated from the same turns whose mean variance it then "predicts".
- The one out-of-sample row, the episode unit, is off by 2.7–3.0× at iterations 100 and
  300.
- The zeroed-fraction check (0.197 predicted vs 0.175 observed for segments at E1's
  iteration 1) is a univariate plug-in tail. It over-predicts segments in 4/4 rows, and it
  is not the bivariate mismatch model of THEORY §4.
- What remains: in this tabular toy the within-turn correlation of δ is ≈ 0
  (|ICC| ≤ 0.034).

### What this shows, and what it does not
- **E1's final-reward gap was a fixed-hyperparameter artefact.** At a well-tuned lr it
  disappears even at the paper's ε.
- **At a fixed ε, turn-level ratios clip about 1.4× more tokens** (19.5% vs 14.1% at the
  paper's ε, E1 lr). The ε that equalises the clip rate is about 1.5× wider.
- **The reward-optimal ε did not move.** In this toy it is "no clip" for both units, at
  both lrs. At lr 0.002 both units saturate from ε_h ≈ 0.0032 upward.
  - An earlier version said "a storage change silently moves the optimal ε". The tuning
    data contradict that, and it has been withdrawn (review S1-2).
- **The ratio unit has a small, reliable effect beyond clip rate.** It shows in the
  matched-rate residual (D − A) and in the tuned AUC gap (E − A\*). The tuned gap is
  0.4% of AUC. Whether that matters in practice is not answerable in a toy.
- **This toy cannot answer the question that matters.** In real LLM RL, the trust region
  is there because large updates destabilise training, and this toy has no such
  instability: clipping never helps.
  - F-ep − A\* final on the evaluation seeds is −0.0009 [−0.0016, −0.0001]. That is
    unadjusted p = 0.04 (Holm 0.16), a weak hint that clipping helped A\* slightly at the
    tuned lr.
  - E3b tried to make clipping useful in this toy and failed (next section). E4 (real
    model) is the remaining route.
- **Every selected tuned config sits on a grid edge** (lr 0.1, largest ε) even after the
  one allowed extension. The tuned optimum is therefore not interior; E3b amendment 1
  extends the lr grid.

### E3b: can the toy be made to need a trust region? No (preregistered negative result)
**Protocol:** [experiments/e3_calibration/PROTOCOL_E3b.md](experiments/e3_calibration/PROTOCOL_E3b.md),
committed before any run.

**Stage 1** screens three regimes that should favour clipping. Each adds PPO epochs per
batch and reward noise. In each regime it runs the episode arm only, over 7 lrs × 5 ε
values plus no clip, on 5 calibration seeds (126 runs per regime, 378 in total). A regime
passes if the best clipped config beats the best unclipped one by ≥ 0.02 in final reward.

| regime (epochs, reward-noise p) | best clipped: final / AUC / zeroed | best no-clip: final / AUC | gap (final) |
|---|---|---|---|
| R1 (4, 0.05) | 0.9991 / 0.9704 / 0.063 | 0.9986 / 0.9658 | +0.0005 |
| R2 (4, 0.30) | 0.9789 / 0.8619 / 0.303 | 0.9779 / 0.8555 | +0.0010 |
| R3 (8, 0.30) | 0.9939 / 0.8722 / 0.486 | 0.9930 / 0.8604 | +0.0009 |

- **No regime passes.** As preregistered, E3b stops at stage 1, and its conclusion is "we
  could not build a toy where clipping helps".
  - Source: `results_e3b/screen_decisions.jsonl` and `regime.json`.
  - The R3 screen was interrupted by a container reboot and resumed. The protocol's
    deviation log records this; the decision lines recomputed after the restart are
    identical to the originals.
- **Consequence:** the toy track ends here. Nothing in E1, E3 or E3b says how the ratio
  unit behaves where a trust region is needed.
- **Exploratory, no criterion:** clipping gives a small AUC advantage, which grows with
  epochs and noise (+0.0046, +0.0064, +0.0118). A protocol with AUC as its pass criterion
  might have passed R3. We did not change the criterion after seeing this.

---

## E4: does storing turns as rows change a pretrained model's GSPO gradient? (real-model evidence)
**Protocol:** [experiments/e4_gpt2_replay/PROTOCOL.md](experiments/e4_gpt2_replay/PROTOCOL.md).
It was committed before any gradient was computed. Amendment 1, which fixed the analysis and
decision rules, was made before any replay result existed. The deviation log covers the
shared-prefix forward, a metric fix, compute and resume deviations, the game's stop-rule
limitation, two pauses for E6, a container reboot, and **one interim number seen by
accident** (the compact 1e-5, k = 1 progress line). Every number below comes from
[`results/E4_RESULTS.md`](experiments/e4_gpt2_replay/results/E4_RESULTS.md) (`analyze.py`,
committed before the run) and
[`results/verl_on_arrays.txt`](experiments/e4_gpt2_replay/results/verl_on_arrays.txt),
unless it is marked exploratory.

**Setup.**
- GPT-2 124M plays a secret-number game. There are two datasets of 256 sampled episodes
  (32 groups of 8):
  - **full:** each turn sees the whole history;
  - **compact:** each turn sees a summary.
- Trainer: fp32, GRPO advantages, episode-unit GSPO (ε = 3e-4/4e-4), Adam, three updates
  over four minibatches of 64. Learning rates 1e-6 and 1e-5.
- At each θ_k, D = ‖g_R − g_ep‖/‖g_ep‖ is computed in the full 124M-parameter space for these
  units R:
  - turn;
  - random cuts (same count as turns);
  - fixed 16-token blocks;
  - token;
  - the correction.
- Old log-probs: recomputed (`recompute`), or the bf16 sampler's (`rollout`, labelled; GPT-2
  logits reach ±150–310).
- Noise reference: N_mb, the minibatch sampling noise of g_ep from a separate baseline job.
  The replication check between that job and the run gives 0 difference.
- Decision rule (amendment 1): **material** if D ≥ N_mb, **negligible** if D < 0.1·N_mb,
  otherwise **sub-noise**. Conclusions about practice use only points in the realism band:
  5–30% of tokens zeroed by the episode-unit clip (token-weighted; the episode unit zeroes
  whole episodes, so this is the token share of clipped episodes).
- **Known limitation, found before any result was read:** the game's stop rule ends most
  turns before the "Guess:" line, so the effective action is usually the first number the
  model writes. The storage-unit measurement compares losses on the same real tokens and is
  unaffected. Any reading of E4 as an *agent* task is weakened.

**Gate: passes.** At k = 0 with recomputed old log-probs, every GSPO unit gives the same
gradient: max D 1.4e-6 (P1). The correction equals the episode unit everywhere: max D
1.6e-6 (P2). Both bounds were 1e-4.

**Results (recompute, k ≥ 1; 12 points per unit).**

| unit | D / N_mb (range) | classes | in-band points (compact 1e-6 k=1; full 1e-6 k=2) |
|---|---|---|---|
| turn | 0.34–0.85 | 12 sub-noise | 0.36; 0.56 |
| random cuts | 0.25–0.75 | 12 sub-noise | 0.31; 0.41 |
| fixed 16 | 0.32–0.91 | 12 sub-noise | 0.42; 0.54 |
| token (GSPO ε) | 0.75–2.78 | 9 material, 3 sub-noise | 1.01; 1.19 |
| correction | D ≤ 1.6e-6 | (exact) | – |

- **Turn rows: sub-noise at every point, in and out of the band.** This is the same picture
  as E6 on Qwen: 34–85% of minibatch noise here, against 34–92% there.
- **Only 2 of 12 points are in the realism band.** The rest zero 37–62% of tokens
  under the episode unit (over-drifted).
- **Turn boundaries matter a little.** D(turn) > D(random) at all 15 turn points
  (recompute and rollout), by a factor of 1.08–1.61. D(turn)/D(fixed16) is 0.86–1.30. So
  the effect is of the same order for any cut. Semantic boundaries add a modest, consistent
  amount on top.
- **The token unit is material at 9 of 12 points.** It is the finest partition and the most
  clip-sensitive at GSPO's ε (P3's ordering holds at every point).
- **Coherence across minibatches (preregistered rule): "coherent" in all 5 runs.**
  - The rule computes excess = mean cos(Δ_k, Δ_k′) − mean cos(g0_k, g0_k′), with
    Δ = g_turn − g_ep. Excess is 0.13–0.40, against a threshold of 0.1.
  - The horizon T* = (N_mb/D)² is 1.4–9.1 steps at every turn point, so every point is
    flagged "practically relevant" (T* ≤ 100).
  - **How to read that flag.** The baseline cos(g0_k, g0_k′) is *negative* in every run
    (−0.07 to −0.17), which inflates the excess. The differences themselves have a mean
    pairwise cosine of only −0.02 to 0.28, from 3 pairs per run. In compact lr 1e-5 they
    are uncorrelated (−0.018), yet "coherent" by the rule. T* assumes perfect coherence.
  - **Exploratory, after the results were read** (`E4_EXPLORATORY.md`). Using the measured
    cosine c, the steps until accumulated difference equals accumulated noise are
    T_c = 1 + (T* − 1)/c.
    - At the two in-band points, T_c is **25.8 and 15.3**.
    - Elsewhere it ranges from 2.4 steps to never (c ≤ 0).
    - This is a hypothesis for a training run, not a result: c is estimated from 3 pairs
      within one rollout batch.
- **Predictions.**
  - P3 holds: D > 0 off-policy, and the token unit is largest.
  - P4 fails. D rises with k in only half the runs, and is never larger at lr 1e-5 than
    at 1e-6 (0 of 6). The same saturation as E6: past ε, both units clip.
  - P5 holds within turn (Spearman 0.84) and fails within random (0.64) and fixed-16
    (0.62). So the credit-space discrepancy ranks the parameter-space effect for turn rows
    only.
  - P6 holds: clip-mismatched tokens carry > 80% of the credit discrepancy in 98% of cases
    (median 0.99).
  - P7 fails: per-episode discrepancy does not rise with the number of turns in both
    advantage strata in any condition (0 of 12).
- **verl's own GSPO function on the same arrays** (`verl_on_arrays.py`, framework
  behaviour on real data):
  - Turn rows vs episode rows gives D_c 0.55–0.93.
  - Turn rows plus the correction give D_c **exactly 0** at all 32 points. D_c compares
    per-token credit arrays (float64 here); the correction reproduces the episode credit
    exactly. Parameter gradients from separate backward passes agree only to fp32 precision
    (max D 1.6e-6, gate P2 above); E7 found the same at nonzero drift (credit relative
    difference ≤ 6.6e-7 in fp32, from summation order).
  - verl's clip fraction is *lower* for turn rows than for episode rows at 10 of 12
    recompute points (ratio 0.67–1.31). The toy's "turn rows clip ~1.4× more" does not
    transfer in direction; the effect on the clip rate is regime-dependent.
  - Exploratory, after the results were read (`clip_direction.py`,
    `results/clip_direction.txt`): storage flips the clip decision on 9–29% of tokens,
    in both directions at all 12 recompute points. 1–13% of tokens are zeroed only with
    turn rows, and 6–23% only with episode rows (token-weighted).
  - `tools/unit_audit.py --e4` reproduces these D_c values from the arrays
    (`results/unit_audit_e4.txt`).
- **Rollout mode (labelled; GPT-2-specific).** The bf16 sampler's log-probs alone zero
  about 48% of tokens (episode unit) at k = 0.
  - Storage numerics: re-encoding each turn as its own row changes log-probs by at most
    6.6e-5 in fp32, but by up to 1.38 nats in bf16 (mean 0.031).
  - GPT-2's logit scale makes these bf16 numbers unrepresentative of modern pipelines.
- **Mismatch model (exploratory).**
  - Fitted on even episodes, it predicts the odd episodes' turn-vs-episode mismatch with
    Spearman 0.60 and MAE 0.058.
  - Exploratory, after the results were read: the trivial predictor (the even half's
    observed mismatch) gets MAE 0.071. So on E4 the model does modestly better than
    trivial; on E6 it tied (0.053 vs 0.054).

**What E4 shows, and what it does not.**
- **Shows**, on GPT-2 with real sampled trajectories: storing turns as rows changes the
  per-minibatch GSPO gradient by 34–85% of minibatch sampling noise. That is sub-noise at
  every point, the same order as on Qwen2.5-0.5B (E6). The correction is exact for the
  per-token credit (D_c = 0 in float64, also inside verl's own loss); the resulting parameter
  gradients agree with the episode unit to fp32 precision (D ≤ 1.6e-6), not bitwise.
  Only 2 of E4's 12 points are inside the realistic clip band.
- **Flags**, by the preregistered rule: the per-step difference is partly aligned across
  minibatches, so it *could* accumulate. Under the measured alignment, it would exceed
  accumulated noise after about 15–26 steps at the in-band points. **E7 tested this
  horizon and it fails** (T_c(8) = 6.0 [5.0, 7.7] steps at fixed θ); the 15–26 figure is
  withdrawn. Online (E8), T_cross = 53.5 [23.8, ∞) steps. That interval overlaps 15–26 at its upper end, but
  the preregistered rule keeps the figure withdrawn because E7 rejects it
  (`experiments/e8_online/RESULTS.md`).
- **Does not show:**
  - any effect on training outcomes;
  - agent-task realism (stop-rule limitation);
  - anything about production numerics (GPT-2's logit scale);
  - independent replicates (one rollout batch per dataset).

---

## E6: does storing turns as rows change a real model's GSPO gradient? (real-model evidence)
**Protocol:** [experiments/e6_qwen_replay/PROTOCOL.md](experiments/e6_qwen_replay/PROTOCOL.md).
It was committed before any rollout was collected. Its deviation log covers the stop rule
(amendment 1), memory (two deviations), the G2 bound (amendment 2) and an exploratory arm
(amendment 3). Every number below comes from
[`results/E6_RESULTS.md`](experiments/e6_qwen_replay/results/E6_RESULTS.md) (preregistered
analysis, `analyze_q.py`) or
[`results/E6_EXPLORATORY.md`](experiments/e6_qwen_replay/results/E6_EXPLORATORY.md)
(`explore_q.py`).

**Setup.**
- Qwen2.5-0.5B-Instruct plays E4's secret-number game, with a corrected stop rule. 128
  episodes in 16 groups of 8; success 0.52; 4.0 turns and 70 response tokens per episode.
- Sampler: bf16, temperature 0.7.
- Trainer: fp32, GRPO advantages, episode-unit GSPO (ε = 3e-4/4e-4), Adam, three updates over
  four minibatches of 32.
- At each θ_k (k = 0..3) the replay computes, on the same tokens:
  - the full-parameter gradient with episode-unit ratios (g_ep) and with turn-unit ratios
    (g_turn), i.e. each turn stored as its own row, as verl's per-row ratio would do;
  - N_mb, the minibatch sampling noise of g_ep, from its 8 micro-batch gradients.
- Decision rule, fixed in advance, on D = ‖g_turn − g_ep‖/‖g_ep‖:
  - **material** if D ≥ N_mb;
  - **negligible** if D < 0.1·N_mb;
  - **sub-noise** otherwise.

**Gates: all pass, with one disclosed amendment.**
- G1: prefix-shared forward = full forward (gradient 1.4e-5).
- G2: at k = 0 every representation agrees in credit space (D_c ≤ 4.3e-7, no clip
  mismatch). The parameter-space D_turn is **1.47e-5**.
  - That would have *failed* the original bound of 1e-5.
  - The bound was raised to 1e-3 before any pass-1 or pass-2 output existed (amendment 2).
    The reason was a real-model check on 8 of the 32 episodes. With δ ≡ 0, two
    deterministic fp32 backward passes, given credits that differ by 4e-7, already differ
    by 2.6e-5 relative to ‖g_ep‖. The credit difference itself accounts for only 5e-7.
  - Read with that in mind: **D below about 1e-4 is fp32 noise here.**
- G3: the correction equals the episode unit (≤ 6e-7).
- G4: pass 1 and pass 2 agree (≤ 2.6e-9).

**Results.**

| lr | k | token δ std | episode zeroed (A≠0) | D | N_mb | D / N_mb | class | cos(g_turn, g_ep) |
|---|---|---|---|---|---|---|---|---|
| 1e-6 | 1 / 2 / 3 | 0.24 / 0.21 / 0.20 | 0.42 / 0.62 / 0.73 | 0.36 / 0.74 / 0.53 | 0.62 / 0.92 / 0.85 | 0.58 / 0.81 / **0.63** | sub-noise ×3 | 0.95 / 0.78 / 0.87 |
| 1e-5 | 1 / 2 / 3 | 1.33 / 0.65 / 0.61 | 0.43 / 0.63 / 0.79 | 0.13 / 0.29 / 0.43 | 0.40 / 0.71 / 0.81 | 0.34 / 0.41 / **0.53** | sub-noise ×3 | 0.99 / 0.96 / 0.90 |
| 3e-8 *(exploratory)* | 1 / 2 / 3 | 0.008 / 0.010 / 0.010 | **0.25** / 0.43 / 0.47 | 0.54 / 0.89 / 0.66 | 0.84 / 0.97 / 0.95 | 0.64 / 0.92 / 0.69 | sub-noise ×3 | 0.91 / 0.69 / 0.82 |

- **Preregistered decision (k = 3): sub-noise at both learning rates.** D/N_mb is 0.63 at
  lr 1e-6 and 0.53 at lr 1e-5.
  - Storing turns as rows changes the minibatch gradient by about half to two thirds of
    its sampling noise. The cosine to the episode gradient is 0.87–0.90.
- **But every preregistered point is outside the realism band.**
  - After a single Adam step, GSPO's ε zeroes 42–79% of the A ≠ 0 tokens (episode unit,
    token-weighted). The band is 5–30%, and GSPO's paper reports about 15% of tokens clipped.
  - In this short-episode game, an episode's ratio averages δ over only about 70 tokens.
    Even lr 1e-6 is far too much drift for ε = 3e-4.
- **The exploratory in-band arm (amendment 3) changes nothing qualitatively.**
  - It was decided after the preregistered results were read. Its learning rate was set
    by a fixed rule from the clip rate alone: 1e-8 gave 0.046 at θ1, so the rule moved to
    3e-8.
  - At θ1, 25% of tokens are zeroed (episode unit), which is in the band; D/N_mb = 0.64.
  - θ2 and θ3 drift out of the band (0.43, 0.47).
- **Across all nine k ≥ 1 points, D/N_mb lies between 0.34 and 0.92,** while token drift
  varies about 170× (δ std 0.008 to 1.33).
  - No point is material and none is negligible.
  - Within this range the storage effect does not shrink with drift. This fits THEORY §4:
    once drift is large relative to ε, the clip decisions are set by within-episode
    heterogeneity rather than by drift size.
- **P3 holds; P4 fails (0 of 4).**
  - Turn and episode disagree on the clip status of 25–30% of A ≠ 0 tokens at lr 1e-6.
  - At lr 1e-5 the disagreement is *lower* (4–19%). P4 predicted that more drift means
    more mismatch, and that is wrong past saturation: when drift is far beyond ε, both
    units clip the same tokens.
  - The prediction was made before the theory was worked out; the failure is kept.
- **P5, bypass mode at k = 0.** If the bf16 sampler's log-probs are used as old log-probs,
  the mismatch alone (token δ std 0.028) zeroes **60%** of tokens (episode unit) at GSPO's ε before any
  update.
  - Turn and episode then disagree on 35% of tokens.
  - The class of problem (rollout-vs-trainer log-prob mismatch) is known: NOVELTY #16,
    #19. These numbers are for an HF bf16 sampler on CPU, not vLLM.
- **Behaviour screen: no systematic preference.** The direction towards success
  (u_succ) and towards fewer turns among successes (u_short) both have ratios of mixed
  sign. At lr 3e-8, k = 1, the u_short ratio is 8.1 only because its denominator
  g_ep·u_short is near 0.
- **Turn semantics do not matter much.**
  - Random cuts with the same number of rows give credit discrepancies close to the turn
    cuts (e.g. lr 1e-6, k = 3: 0.75 vs 0.75; lr 3e-8, k = 3: 0.92 vs 0.87).
  - The drift is barely clustered by turn (ICC −0.02 to 0.02).
  - What matters is how many tokens each ratio averages, not where the cuts fall.

**Exploratory: THEORY §4's mismatch model, out of sample**
([`results/mismatch_model.md`](experiments/e6_qwen_replay/results/mismatch_model.md)).
- The model is fitted on half the episodes of each condition: μ by advantage sign, σ, and
  within-episode ρ. It then predicts the other half's turn-vs-episode mismatch.
- Mean absolute error over 38 held-out halves: **0.053**. A trivial predictor, the other
  half's observed fraction, gets 0.054.
- The model is close at small and moderate drift. It over-predicts at lr 1e-5, k = 1 and
  k = 3 (0.12–0.14 predicted vs 0.03–0.11 observed).
- So the exchangeable model gets the magnitude from drift statistics alone, but no better
  than measuring the mismatch directly. Its use would be extrapolation, for example to
  another ε, and that is untested.

**What E6 shows, and what it does not.**
- **Shows**, on a 0.5B instruct model with real sampled trajectories, at GSPO's ε: storing
  turns as rows changes the per-minibatch GSPO gradient by an amount of the same order as
  minibatch sampling noise (34–92% of it). This holds at every drift level tested, including
  one in-band point. There is no sign that the change points in a consistent behavioural
  direction.
- **Does not show:**
  - any effect on training outcomes;
  - whether the difference accumulates across steps or averages out (only its dot
    products with two directions were kept);
  - behaviour at production scale (long responses, vLLM, warm Adam state, larger models).
- **Design limits:**
  - one rollout batch, so the 9 points are not independent replicates;
  - fresh Adam, whose first steps move every parameter by about lr; that is one likely
    reason the drift is so large (not tested);
  - CPU fp32 training.
- **Bottom line for the central question.** On this evidence the representation acts like
  an extra source of gradient noise, comparable to sampling a different minibatch. It is
  not a large deterministic bias and it is not negligible. Whether that changes what a
  training run learns needs a training run.

---

## T1: is the bug harness better than five simple tests? (framework reproduction)

**Why:** `benchmark/LIMITATIONS.md` says the harness's headline result (A3 catches 6/8 built
and 3/5 held-out historical bugs) had not been compared with:
- the tests a framework maintainer would write;
- polgrad itself (A1 is only polgrad-*inspired*).

**Arms, all on the same 12 bug SUTs (real code at the pre- and post-fix commits):**
- **X: five fixed invariance tests.** `benchmark/expert_tests.py`, committed in 77fecf9
  before it ran.
  - **What X is, precisely** (review S2-10): an *ablation of the harness*, not
    independent maintainer tests.
  - X1, X2 and X5 are the harness's relations R12, R13 and R04; X3 is a variant of R15.
  - They run through the harness's own SUT glue (its DP and micro-batch emulation), its
    batch generator, its per-SUT domain and its comparator, on one fixed batch.
  - A maintainer would have to write that glue, which is the hand-transcribed part
    (LIMITATIONS #4).
  - X1 micro-batch invariance, X2 DP invariance, X3 move-the-cut, X4 scalar loss equal
    across layouts, X5 padding width.
  - One fixed hand-sized batch. No declared objective, no reference implementation, no
    random search, no shrinking.
  - Strict equality: relative max-abs error ≤ 1e-5, and a rescaling counts as a failure.
  - Two variants: X-on runs at σ = 0; X-off adds one off-policy point at σ = 0.3.
- **polgrad 0.2.1 (PyPI).** `benchmark/polgrad_arm.py` calls
  `polgrad.testing.assert_conforms(fn, reference)` on the real function extracted at each
  commit, with polgrad's own seeded batches at rtol 1e-9. By polgrad's documented scope,
  only 2 of the 12 bugs are testable: the loss given advantages, one call, one row per
  sequence. The scope reasoning for each bug is in the module docstring.
- **Harness arms** A1 (our polgrad-style reference check) and A3, from `benchmark/RESULTS.md`
  and `benchmark/HELDOUT.md`. Not re-run.

**Commands:**
```bash
.venv/bin/python -m benchmark.expert_tests
```
```bash
.venv/bin/python -m benchmark.expert_tests --table
```
```bash
uv pip install --python .venv/bin/python --no-deps polgrad==0.2.1
```
```bash
.venv/bin/python -m benchmark.polgrad_arm
```

**Raw output:** `benchmark/results/expert/*.json`, `TABLE.md`, `expert_run.log`;
`benchmark/results/polgrad/polgrad_arm.json`.

| bug | defect site | A1 (ref only) | A3 (harness) | polgrad 0.2.1 | X-on (5 tests) |
|---|---|---|---|---|---|
| slime-2457 | advantage stats over segments | miss | **R15** | out of scope | **X4** |
| transformers-ga | grad-accumulation mean of means | miss | **R12** | out of scope | **X1, X4** |
| slime-2247 | dual-clip c not forwarded | miss | miss | out of scope (no dual clip) | miss |
| skyrl-1353 | KL-loss gradient zeroed | **ref** | **ref** | out of scope (KL stripped) | miss |
| skyrl-1507 | step-wise advantage broadcast | miss | **R15** | out of scope | **X3, X4** |
| prime-2562 | local DP token count | miss | **R13** | out of scope | **X2, X4** |
| openrlhf-gspo | GSPO token-weighted | **ref** | **ref** | **deviates** pre, conforms post | miss |
| verl-5366 | missing × dp_size (rescale) | miss | miss (scale, by design) | out of scope (DP) | **X2 (scale), X4** |
| slime-1372 (held-out) | REINFORCE++ KL on masked tokens | **ref** | **ref** | out of scope | miss · X4 flag on post (near-zero loss, see below) |
| openrlhf-df78645 (held-out) | micro-batch token mean | miss | **R12** | out of scope | **X1, X2, X4** (fixed side = `later`, as pre-registered for the harness) |
| skyrl-1296 (held-out) | micro-batch token mean | miss | **R12** | out of scope | **X1, X2, X4** |
| verl-5417 (held-out) | missing 1/B (rescale) | miss | miss (scale, by design) | **deviates** pre, conforms post | miss |
| **detected** | | **3/12** | **9/12** | **2/12** (2/2 in scope) | **7/12** |

X-off detects exactly what X-on detects: adding an off-policy point changed nothing on this
bug set.

**Reading:**
1. **Every harness catch is one of two kinds: a reference-oracle catch or a layout catch.**
   The harness's layout catches (R12, R13, R15) are all reproduced by the same relations
   run on one hand-sized batch at σ = 0, without search. As an ablation, this shows the
   harness's machinery added no detection on this bug set:
   - random batch generation;
   - 60 trials;
   - declarations and calibration;
   - off-policy points;
   - shrinking.

   The union of A1 and X-on catches 10/12 and A3 catches 9/12. At n = 12 these are
   indistinguishable, so no ranking is claimed.
2. **Scale tolerance hides rescaling bugs, and whether that matters depends on the setup.**
   - verl-5366 (missing × dp_size) is caught by X2 and X4. verl-5417 (missing 1/B) is
     caught by polgrad.
   - Within one run, dp_size and usually B are constant, so the error is a constant scale.
     Adam absorbs that (Lemma 1b). An earlier version argued that the factors are "not
     constant", which was wrong in the benchmark configuration (review S2-11).
   - Two harms remain:
     - **Global gradient-norm clipping:** a constant scale changes how often the
       threshold binds.
     - **Mixed loss terms:** the scaled term is combined with terms aggregated
       differently (KL, entropy, auxiliary losses), so the relative weights change.
   - When either applies, the bug changes training; otherwise it does not. Strict
     equality flags both cases; a scale-tolerant oracle flags neither.
3. **polgrad is precise inside its scope and blind outside it.** 2/2 in scope, and both
   fixed sides conform to 1e-15. Ten of the 12 bugs sit in advantage estimation, batching,
   micro-batching or DP, which its API excludes by design. That is a statement about
   scope, not a defect.
   - The scope classification was committed together with the results (b686136), so it
     was not preregistered.
   - The polgrad arm is not glue-free either. For verl-5417 the PPO-clip loss around
     `agg_loss` is hand-written, and the `agg_loss` arguments were chosen by us
     (review S3-5).
4. **False positive in X: one, an artifact of the test's tolerance.** slime-1372 post fails
   X4 at σ = 0 on the padded layout:
   - The loss value is 1.8e-9 and the absolute change is about 2e-8.
   - The preregistered relative-error test turns that into a relative error of 11.
   - With an absolute tolerance (torch.testing's float64 default, atol 1e-7), it passes.
   - X5, the gradient under the same padding, passes.

   This is reported as a flag, not explained away. Under the preregistered rule it is a
   false positive, counted against the slime-1372 post side.
5. **The false-positive accounting is asymmetric** (review S2-10, S3-6):
   - A3's zero false positives came after four declaration and calibration revisions made
     on these same bugs (`benchmark/RESULTS.md`).
   - X is charged one under a no-revision rule.
   - Fixed side: for openrlhf-df78645, X uses the `later` fixed side, as preregistered for
     the harness. Checked in `results/expert/openrlhf-df78645_post.json`: with `post`, X1
     and X4 also fail on the fixed side, so X would carry 3 false positives instead of 1.
     The detection count is unchanged either way, because X2 separates pre from post.

**Exploratory (added after the comparison above): current GSPO code.** Same five tests on
slime and SkyRL GSPO at their pins (8ec3d9ed, 22151940). Results are in
`benchmark/results/expert/live_*.json`; command:
```bash
.venv/bin/python -m benchmark.expert_tests --live
```

| SUT | X3 at σ = 0 | X3 at σ = 0.05 | X3 at σ = 0.3 |
|---|---|---|---|
| slime gspo | pass | **fail** | **fail** |
| slime gspo-wideclip | pass | **fail** | **fail** |
| skyrl gspo/token_mean | pass | **fail** | **fail** |
| skyrl gspo-wideclip/token_mean | pass | **fail** | **fail** |
| skyrl gspo/sequence_mean | **fail** (linear row weighting) | fail | fail |

X1, X2 and X5 pass everywhere. X4 behaves like X3. This is THEORY.md Prop. 3 on real
framework code: the move-the-cut test sees the ratio-unit behaviour only off-policy. The
off-policy variant made no difference on the historical bugs. It is the variant the
central question needs.

Two qualifications (review S3-1, S3-7):
- **"Pass on-policy" used exact float64 δ = 0.** With a bf16 recompute, δ is not exactly
  0, and at GSPO's ε the test can already fail on-policy.
- **Under strict equality, move-the-cut fails for *every* sequence-ratio objective at any
  δ ≠ 0.** That includes algorithms that declare a segment-level ratio on purpose (HISPO,
  GSsPO, CM-GSPO). The test is a check *against the declared ratio unit*. It is a
  property to test when the declared unit is the episode, and a false-positive generator
  otherwise.

**Verdict on the testing contribution (stated plainly):**
- The harness is not a stronger bug finder than five simple tests plus a reference check.
- If a testing artifact is published, it should be:
  - the five tests, with strict equality;
  - plus move-the-cut at an off-policy point;
  - plus polgrad-style conformance for the loss.

  The harness should not be the published artifact.
- The bug set was read before both the harness relations and these tests were written.
  The tests are generic, but their author knew the bug classes, so the same selection bias
  applies to both.
