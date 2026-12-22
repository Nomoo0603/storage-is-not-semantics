# E3b protocol: episode vs segment GSPO where the trust region matters

Written 2026-12-17, after E3's results (EXPERIMENTS.md), before any E3b run. E3 found that
in its toy, clipping never helps, so the toy could not answer whether the ratio unit
matters where a trust region is needed. E3b makes clipping matter by adding PPO epochs and
reward noise. It then asks the practical question:

**If a run tuned for episode-level ratios silently switches to segment storage, keeping its
hyperparameters, does it get worse? And does retuning recover the loss?**

Code: `e3.py` with two opt-in keys, `epochs` and `noise`. The defaults reproduce E3 bit for
bit, which was checked on seed 200, arm B. Driver: `run_e3b.py`.

## Stage 1: regime screening (episode arm only)
Regimes, tried in this order. The first that passes is used:

| regime | epochs | reward noise |
|---|---|---|
| R1 | 4 | 0.05 |
| R2 | 4 | 0.3 |
| R3 | 8 | 0.3 |

Everything else is as in E3: P = 8 prompts, G = 8, K ~ U{1..4} turns of L = 4 tokens,
V = 6, M = 4 minibatches, 600 iterations, Adam.

- **Screening grid (episode unit only):**
  - lr ∈ {0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1};
  - clip multiplier k ∈ {1, 4, 16, 64, 256} × (3e-4, 4e-4), plus no clip.
  - Calibration seeds 100–102.
- **Pass criterion:** the best clipped config's mean final reward exceeds the best unclipped
  config's by ≥ 0.02.
- Only the episode arm is used to choose the regime, so the choice cannot favour either
  storage.
- If no regime passes: stop, and report that we could not build a toy where clipping
  helps.

## Stage 2: tuning in the chosen regime (seeds 100–102, same grids, equal budgets)
- **A\*:** episode, best over the 35 clipped configs (from stage 1).
- **F-ep:** episode, no clip, best over 7 lrs (from stage 1).
- **E:** segment, best over the same 35 clipped configs.
- **F-seg:** segment, no clip, best over 7 lrs.
- **H:** token ratio, lr × ε_h ∈ {0.0256, 0.1, 0.2, 0.4, 0.8} (ε_l = 0.75 ε_h). 35 configs.
- **D\*:** segment at A*'s lr, with ε = A*'s ε × {1, 1.25, 1.5, 2, 3, 4}. Choose the
  multiplier whose calibration zeroed-token rate is closest to A*'s. Chosen by clip rate,
  not by reward.

Selection: highest mean final reward; ties within 0.002 go to the higher AUC (as in E3). No
grid extension in E3b. Edge selections are reported.

## Stage 3: evaluation (seeds 200–229, paired)
Arms:
- A\*, E, F-ep, F-seg, H, D\*;
- **B\***: segment with A*'s exact config (the silent storage switch);
- **G**: segmented storage plus the exact episode ratio, with A*'s config. It must match
  A\*.

## Hypotheses and metrics
- **Primary (H-b1):** B* − A* final reward < 0. The silent switch hurts.
- **Key secondary (H-b2):** E − A*. Does retuning recover it?
  - Equivalence margin ±0.01, as in E3.
- **Other secondaries:**
  - F-seg − F-ep: the unit without clipping;
  - D* − A*: matching the clip rate;
  - AUC versions of every contrast;
  - zeroed fraction by advantage sign;
  - KL, update norm, last-50 SD;
  - the gradient diagnostics against the episode unit.
- **Statistics:** paired t and bootstrap 95% CIs. Holm correction over the 6 non-G
  contrasts against A\*.

## Expected result
- **Prior:** B* − A* is negative, and somewhere around −0.01 to −0.05. Retuning (E)
  recovers most of it, as in E3.
- **Surprising results:**
  - B* ≥ A\*: the extra clipping of segment storage acts as useful extra regularisation in
    the noisy regime;
  - E < A* by more than 0.01: the unit matters beyond clip rate once clipping is needed;
  - F-seg ≠ F-ep.

## What this cannot show
It is still a tabular toy with ρ ≈ 0 within turns. Real LMs have correlated per-token
drift (E4 measures ρ on GPT-2). Training impact on a real model remains untested (E5).

## Deviation log
- **2026-12-17, execution only.** Stage 1 runs with one worker process (`E3_PROCS=1`) at
  low priority, alongside E4.
  - `run_many` now reads its process count from `E3_PROCS`, with a default of 4.
  - Each run is seeded by its own config, so the number of workers does not change any
    result.
- **2026-12-17 ~16:04 UTC, amendment 1 (design).** Prompted by adversarial review 1, S1-4
  (`reviews/ADVERSARIAL_REVIEW_1.md`). Made while stage 1 was still running. At that point
  I had seen only the screen's progress counter, and no stage-1 result or decision.
  - **Extended lr grid:** stage 2 adds lr ∈ {0.2, 0.5} for every arm. That includes the
    episode arm (clipped k ∈ KS, and no clip), so A\* and F-ep are re-selected over stage 1
    plus these rows.
  - **Unchanged:** stage 1 and its pass criterion use the original grid. D\* is built
    around the re-selected A\*.
  - **Why:** in E3 every tuned arm sat at the lr edge (0.1). There, final reward sat at
    ~0.998, so the ±0.01 equivalence margin could not fail.
  - **Ceiling rule** (interpretation, fixed now):
    - If the A\* and E evaluation means are both ≥ 0.99, the final-reward equivalence
      (H-b2) is declared **uninformative**, and the AUC contrast E − A\* is the decisive
      one for "does retuning recover the loss".
    - Whatever the means, AUC contrasts are reported alongside final reward with equal
      prominence.
  - **Edges:** the lr-edge report now uses {0.001, 0.5}.
- **2026-12-17 ~17:00 UTC, execution only.** A container reboot killed the R3 screen at
  about 102/126 runs.
  - It was restarted at 17:01 with `E3_PROCS=2`. `run_many` skipped the 354 completed
    rows and ran the remaining 24.
  - On restart, `screen()` re-appended its R1 and R2 decision lines. They were recomputed
    from the same rows and are identical to the originals: checked, 5 lines, 3 distinct
    regimes.

## Result (stage 1): no regime passed. E3b stops here, as preregistered.
Source: `results_e3b/screen_decisions.jsonl`, `results_e3b/regime.json` (`{"pass": false}`).
In the table, "best clipped" is the best of 35 configs and "best no-clip" the best of 7.
Final reward and AUC are means over the 5 calibration seeds; "zeroed" is the clipped config's
zeroed fraction.

| regime (PPO epochs, reward-noise p) | best clipped (lr, ε_l/ε_h) | final | AUC | zeroed | best no-clip (lr) | final | AUC | gap (final) |
|---|---|---|---|---|---|---|---|---|
| R1 (4, 0.05) | 0.05, 0.0192/0.0256 | 0.9991 | 0.9704 | 0.063 | 0.02 | 0.9986 | 0.9658 | **+0.0005** |
| R2 (4, 0.30) | 0.02, 0.0048/0.0064 | 0.9789 | 0.8619 | 0.303 | 0.01 | 0.9779 | 0.8555 | **+0.0010** |
| R3 (8, 0.30) | 0.02, 0.0012/0.0016 | 0.9939 | 0.8722 | 0.486 | 0.005 | 0.9930 | 0.8604 | **+0.0009** |

- **Criterion:** a gap of at least 0.02 in final reward. No regime comes within 20× of it.
- **Stated outcome:** "we could not build a toy where clipping helps". Adding PPO epochs
  and reward noise did not make a trust region useful in this toy.
- **The ratio-unit question is therefore not answered** in the regime where clipping
  matters. E3's toy results describe a regime in which the clip is, at best, harmless.
- **Exploratory, not a criterion:** clipping gives a small AUC advantage that grows with
  epochs and noise: +0.0046, +0.0064, +0.0118.
- Stages 2–4 were not run.
