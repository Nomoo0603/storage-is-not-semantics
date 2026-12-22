# E3 protocol: episode- vs segment-level GSPO under fair calibration

Written 2026-12-17 and committed before any tuning or evaluation run. Only a 30-iteration
smoke run (seed 999, lr 0.002, paper clip) was executed before this note. It is exploratory
and used for no decision. The code is `e3.py` at the commit that adds this file.

## Question
E1 reported that segment-level GSPO (one ratio per stored turn) loses 7.7% final reward
against episode-level GSPO (paired diff −0.0376, 20/20 seeds). E1 had two problems:
- The learning rate was calibrated on the episode arm only.
- Both arms used the paper's clip range.

Shorter ratio units have higher log-ratio variance. They therefore clip more at a fixed ε
(E1: 19.6% vs 14.2%). **Does the gap survive equal-budget tuning of lr and ε per arm?**

## Hypotheses and competing explanations
- **H1 (primary).** After equal-budget tuning of (lr, ε), tuned segment GSPO (arm E) still
  has a lower final reward than tuned episode GSPO (arm A*).
- **C1, clip frequency.** The gap is a fixed-ε artefact. Then arms C (ε tuned) and D (ε
  matched to the episode clip rate) close most of it.
- **C2, lr calibration.** The gap is an artefact of tuning lr on the episode arm. Then E
  closes it.
- **C3, ratio unit beyond clipping.** Without clipping (arms F) the units still differ.
  Then the unit changes the optimization even when no token is clipped.
- **Null of interest.** If E ≈ A* (|diff| < 0.005, CI inside ±0.01), the conclusion is:
  "storage changes the optimal clip range, so retuning recovers performance". This is
  itself a practical result: a storage change silently invalidates tuned hyperparameters.

## Arms (evaluation)
| arm | unit | lr | clip (ε_l, ε_h) | how chosen |
|---|---|---|---|---|
| A | episode | 0.002 | paper (3e-4, 4e-4) | E1 setting (replication on new seeds) |
| B | segment | 0.002 | paper | E1 setting |
| C | segment | 0.002 | tuned over the ε grid | 6 configs |
| D | segment | 0.002 | ε whose calibration clip rate is closest to A's | clip-matching grid, not reward |
| E | segment | tuned | tuned | full grid, 36 configs |
| A* | episode | tuned | tuned | full grid, 36 configs |
| F-ep | episode | tuned | none | lr grid, 6 configs |
| F-seg | segment | tuned | none | lr grid, 6 configs |
| G | recon (segmented storage + episode ratio from sufficient statistics) | A*'s | A*'s | must equal A* |
| H | token (PPO/GRPO ratio) | tuned | tuned (token grid) | full grid, 36 configs |

**Why H.** The token-level clipped ratio is the dominant published and upstream alternative
(PPO, GRPO, DAPO). Turn- and segment-level ratios are already covered by C, D and E, and they
are the explicit design of HISPO, GSsPO and CM-GSPO. Prefix and cumulative ratios (CTPO,
MinPRO) are not tested here. That is a stated limitation.

## Grids (fixed now)
- lr ∈ {0.001, 0.002, 0.005, 0.01, 0.02, 0.05}.
- Episode/segment ε multiplier k ∈ {1, 2, 4, 8, 16, 32}, with (ε_l, ε_h) = k·(3e-4, 4e-4).
- Token arm ε_h ∈ {0.0016, 0.0064, 0.0256, 0.1, 0.2, 0.4}, with ε_l = 0.75·ε_h.
- D clip-matching grid at lr 0.002: k ∈ {1, 1.25, 1.5, 1.75, 2, 2.5, 3}.
- **Grid edge rule.** If any tuned arm selects an edge value, that dimension is extended by
  one step for all arms tuned in that dimension, with equal extra budget. Any extension is
  recorded as a deviation.

## Seeds and selection
- Calibration seeds: 100, 101, 102. Evaluation seeds: 200–229 (n = 30). They are disjoint
  from each other and from E1's seeds 0–19.
- Selection criterion: highest mean final reward (mean of the last 10 iterations) over the
  calibration seeds. Ties within 0.002 go to the higher AUC.
- Evaluation uses every arm's selected config on all 30 evaluation seeds. Seeds are paired:
  the same environment and rollout RNG seed in every arm.

## Metrics
- **Primary:** final reward, paired difference E − A*, 95% t CI and bootstrap CI.
- **Secondary**, each as a paired difference against A*:
  - AUC;
  - fraction of gradient-zeroed tokens, split by advantage sign;
  - k3 KL(old‖new) mean and max;
  - per-step update norm;
  - std of reward over the last 50 iterations (stability);
  - gradient cosine and relative discrepancy vs the episode-unit gradient on the same
    minibatch (every 5th iteration).
- G vs A*: maximum absolute difference in final reward per seed. Expected 0 to within float
  rounding (identical gradients). A nonzero gap would only come from summation-order
  rounding amplified over 600 iterations, and it is reported as such.

## Multiplicity
H1 is the single primary test. The other arm contrasts are secondary and reported with
unadjusted 95% CIs and Holm-adjusted p-values (8 contrasts against A*).

## Sample size
- E1's paired SD of the final-reward difference at fixed hyperparameters was 0.0035.
- With different tuned lrs, the pairing weakens. I expect a paired SD up to ~0.03.
- With n = 30 the standard error is then ≈ 0.0055, so a difference of ~0.015 (about 3% of
  the reward) is detectable at α = 0.05 with ≈ 80% power.

## Expected result, and what would be surprising
- **My prior:** tuning ε for the segment arm closes most of the gap. E − A* lands within
  ±0.015, with an uncertain sign.
- **Surprising:**
  - (a) a gap still ≥ 0.03 after tuning;
  - (b) segment beating episode by more than 0.015, which would support HISPO-style claims;
  - (c) F arms showing a larger gap than clipped arms.
- **What would invalidate "storage silently changes the optimizer" as a practical concern
  in this toy:** E ≈ A*, and C/D ≈ A. Then retuning ε fully absorbs the representation
  change.

## Additional analyses (pre-declared, secondary)
- **Drift sensitivity.** The selected configs of A*, E and H, rerun at M = 2 and M = 8
  minibatches, 10 evaluation seeds each (200–209). Not retuned. That is a stated limitation.
- **Mechanism.**
  - Measure the variance of the unit mean log-ratio as a function of unit length, at
    matched parameters (from the E and A* runs' first off-policy minibatches).
  - Compare it with the clip rate predicted by a Gaussian model:
    P(|mean| > log(1+ε)) with variance σ²/n·(1+(n−1)ρ), where ρ is the within-unit
    correlation of token log-ratios.

## Stopping
- Every run listed above is executed and reported.
- No other configuration will be run and then hidden.
- Anything run after this note that is not listed here is labelled exploratory.

## Deviation log
- **2026-12-17, after the tuning grid (384 runs, `results/tune.jsonl`), before any evaluation
  run.** The selection put edge values on arms E, A*, F-ep, F-seg (lr = 0.05) and E, A*, H
  (largest ε). As declared, each dimension is extended by one step, once, for every arm
  tuned in it:
  - lr 0.1, with every ε;
  - k = 64 (ε_h 0.0256), with every lr, including C's lr 0.002;
  - token ε_h 0.8, with every lr;
  - no-clip, at lr 0.1.

  That adds 3 seeds × 35 configs (`results/tune_ext.jsonl`). If an arm still selects an
  edge after this, it is reported as such and not extended again.
- **Observation that motivates a follow-up, recorded before evaluation.** On the
  calibration seeds, final reward rises with lr in every arm and saturates near 1.0 at
  lr 0.05. At every lr, the unclipped arms do at least as well as any clipped arm. So in
  this toy, clipping never helps. The primary contrast (final reward, E − A*) will
  probably sit at the ceiling. It will still be run and reported as declared. The question
  "does storage change the optimizer where the trust region matters?" needs a regime in
  which clipping helps. That is a separate, separately preregistered experiment (E3b),
  not a replacement for E3.
