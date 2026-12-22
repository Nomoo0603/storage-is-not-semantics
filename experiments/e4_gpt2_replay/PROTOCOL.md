# E4 protocol: storage representation and the GSPO gradient on a real pretrained model

Written 2026-12-17, while the rollouts were being collected. Committed before any gradient
was computed on them. The collection code (`game.py`, `collect.py`) was smoke-tested on
14 episodes (exploratory, not part of the data). The data are whatever `collect.py`
produces at seed bases 1 000 000 (full) and 2 000 000 (compact). Nothing is filtered.

## Question
On a real pretrained LM with real sampled multi-turn trajectories and real off-policy
drift, how much does the choice of ratio unit change the full-parameter GSPO gradient? Six
units are compared:
- episode;
- natural turn;
- random cuts;
- fixed-length cuts;
- token;
- segmented storage with the exact episode ratio (the correction).

Does the change depend on drift, trajectory length, number of turns, success, or
advantage sign? Can it be predicted from logged log-ratios alone, without gradients?

**Evidence level:** real-model evidence about gradients. It says nothing about training
impact (that is E5).

## Setup (fixed now)
- **Model:** GPT-2 124M (`/home/user/models/gpt2`, sha256 in SHA256SUMS; legacy HF bucket
  copy). Policy π = softmax(logits / 0.7).
  - Sampler: bf16 weights.
  - Trainer: fp32.
- **Environment:** secret-number game (`game.py`): 1..10, at most 5 turns, reward 1 if
  solved. Two datasets of 32 groups × 8 episodes:
  - **full:** each turn conditions on the whole history;
  - **compact:** each turn conditions on instructions plus a deterministic summary of
    earlier guesses (environment-side compaction; turns have different conditioning
    histories).
- **Advantages:** GRPO, (r − mean_g) / (std_g + 1e-6) over each group of 8 (std with
  Bessel correction). Zero-variance groups give A = 0.
- **Rollout batch:** 256 episodes, shuffled once (seed 0) into 4 minibatches of 64.
- **Drift paths:**
  - Starting from θ0, take one Adam step (β = 0.9/0.999, eps 1e-8, grad-norm clip 1.0)
    per minibatch on the **episode-unit** GSPO loss with old = recomputed fp32 log-probs.
  - θ_k is reached after minibatches 0..k−1.
  - Two learning rates, 1e-6 and 1e-5, give two drift levels.
  - Evaluation points: k = 0, 1, 2, 3, each on minibatch k at θ_k. These are exactly the
    gradients a trainer would compute.
- **Loss (shared linear weighting):** per-episode token mean, then mean over the 64
  episodes. Only the ratio unit differs between representations, which isolates the
  nonlinear effect. GSPO ε = (3e-4, 4e-4).
- **Old log-probs:** two modes.
  - `recompute`: fp32 trainer at θ0 (standard PPO).
  - `rollout`: the bf16 sampler's log-probs, i.e. bypass mode. This is real
    train/inference numeric drift.

## Representations
| name | ratio unit |
|---|---|
| episode | all model tokens of the episode (intended GSPO; reference g_0) |
| turn | one model turn (step-wise storage, as in verl V1 multi-output, slime, SkyRL step-wise) |
| random | per episode, n_turns − 1 cuts at uniform random token gaps (seed 0); same count as turn |
| fixed16 | consecutive blocks of 16 model tokens (fixed-length chunking) |
| token | one token, GSPO ε (finest-partition limit) |
| recon | turn-row storage + scatter-added detached (Σδ, n) per episode → exact episode ratio (the correction; separate code path) |
| ppo_token | token ratio with PPO ε (0.2, 0.28): the standard alternative algorithm, not a storage variant |

Framework-native losses (verl, slime, SkyRL, TRL, NeMo RL adapters) get a credit-space
comparison: turn rows vs episode rows within each framework, from the saved per-token
arrays. These comparisons are secondary.

## Metrics (per dataset × lr × k × old-mode × representation)
- **Parameter space:** D = ‖g_R − g_0‖ / ‖g_0‖ and C = cos(g_R, g_0), with g_0 = episode,
  same old-mode.
- **Noise reference:** N = ‖g_0^(h1) − g_0^(h2)‖ / ‖g_0‖, the two halves of the minibatch
  (episodes 0–31 and 32–63). This estimates the relative sampling standard deviation of
  ĝ.
- **Credit space:** D_c = ‖c_R − c_0‖ / ‖c_0‖. This is computable from logged
  log-probs alone, so it is the candidate diagnostic.
- **Clip-mismatch fraction:** the share of tokens whose active/zeroed status differs
  from the episode unit.
- **Share of ‖c_R − c_0‖² from clip-mismatched tokens.**
- **Drift statistics:**
  - token log-ratio mean and std;
  - within-turn ICC ρ;
  - std of unit-mean log-ratios per unit type.
- **Bias coherence:** cos(g_turn − g_0 at k, g_turn − g_0 at k′) for k ≠ k′, same path.
- **Per-episode credit discrepancy** vs number of turns, model tokens, success and
  advantage sign (Spearman).
- **Storage numerics (full dataset, minibatch 0, θ0):** max |ℓ_turn-row − ℓ_joined| when
  each turn is run as its own row (prefix + turn), in fp32 and in bf16.

## Predictions (written before any gradient is computed)
- **P1 (exact, theory):** at k = 0 with `recompute`, every GSPO representation gives the
  same gradient. Expected D ≤ 1e-5 (fp32 rounding).
- **P2 (exact, theory):** recon = episode in every condition. Expected D ≤ 1e-5.
- **P3:**
  - For k ≥ 1, and for `rollout` at every k, D(turn), D(random), D(fixed16) and
    D(token) are > 0.
  - The ordering by partition fineness is D(token) ≥ D(fixed16), D(turn), D(random).
  - Magnitude: I have no strong prior. If forced: D(turn) between 0.05 and 1 at lr 1e-5
    and k ≥ 1.
- **P4:** D increases with drift: with k at fixed lr, and from lr 1e-6 to 1e-5.
- **P5:** D_c predicts D. Spearman ρ > 0.8 across all non-trivial conditions.
- **P6:** clip-mismatched tokens account for > 80% of ‖c_R − c_0‖².
- **P7:** per-episode credit discrepancy rises with number of turns (Spearman > 0).
- **No prior on:**
  - D relative to N;
  - bias coherence;
  - whether the bf16 `rollout` mode at k = 0 already produces material D. If it does,
    every framework that uses rollout log-probs as old log-probs is affected even
    on-policy.

## What would be surprising / invalidating
- P1 or P2 failing beyond 1e-4 would mean a bug in the replay code. All results would then
  be withheld until it is found.
- D(turn) ≈ D(random) ≈ D(fixed16) would mean semantic turn boundaries do not matter, only
  unit length.
- A within-turn ICC near 1 would mean unit means barely average out noise. Splitting
  would then matter little for variance, and the effect would come from heterogeneous
  drift across turns.

## Stopping
Every condition listed above is run once and reported. No representation, metric or
condition is dropped after seeing results. Anything added later is labelled exploratory.

## Deviation log
- **2026-12-17.** The storage-numerics run was stopped after 31 CPU-minutes, before it
  produced output. bf16 matmuls are emulated on this CPU and are very slow, and the job was
  starving the main replay.
  - It will be rerun after the replays with fp32 on all 64 episodes of minibatch 0 and
    bf16 on the first 8 episodes only.
  - The sampler-vs-trainer comparison (bf16 KV-cache sampling vs fp32 recompute) needs no
    bf16 trainer pass. It comes from the stored `logp_rollout` and is reported in full.
- **2026-12-17, 15:31 UTC: replay restarted with a shared-prefix forward. Decided on
  runtime alone; no replay output had been read.**
  - The first `full 1e-5` run took 21 min per evaluation point. At that rate the four runs
    would take about 13 h: about 1.4 h per full-history run and about 5 h per compacted
    run, since compacted rows re-encode their context.
  - Every row starts with the same 267 tokens (264 for compact): the instructions and the
    few-shot games.
  - `forward_logp` now encodes that prefix once per micro-batch, batch 1 with gradient.
    It repeats its key/value cache over the micro-batch's rows, and each row's suffix
    attends to it. The function is mathematically the same; only fp32 summation order
    changes.
  - Checked against the original implementation (`forward_logp_full`, kept) on 4 episodes
    of minibatch 0 at θ0. Output in `results/prefix_equivalence_{full,compact}.json`:

    | dataset | max abs log-prob diff | relative gradient diff | gradient cosine |
    |---|---|---|---|
    | full | 3.6e-5 | 2.1e-5 | 1 − 2e-10 |
    | compact | 5.2e-5 | 1.4e-5 | 1 − 8e-11 |

    The gradient is for a random credit vector. Within a run, every representation uses
    the same forward, so P1/P2 are unaffected.
  - The aborted run's only output (`k=0` arrays and log) is kept unread in
    `results/aborted_run1/`.
- **2026-12-17: metric code fix found by the same check.**
  - `cos` and the norms were computed in float32 over 1.24e8 entries, and a cosine came
    out as 1.013.
  - All parameter-space norms, differences and cosines are now computed in float64.
  - This fix was made before any replay metric was read.
- **2026-12-17 ~16:07 UTC: amendment 1 (analysis and decision rules), made before any
  replay result was read.**
  - Prompted by adversarial review 1, S2-7 to S2-9 (`reviews/ADVERSARIAL_REVIEW_1.md`).
  - At this time `replay_full_1e-5.log` contained no completed point (`grep -c "done at"`
    = 0). Nothing from E4 had been read except progress and runtime.
  - Items 1–6 change interpretation, items 7–8 add analyses, item 9 adds a job; no
    condition is dropped.
  1. **P1 and P2 are implementation checks, not predictions.**
     - At k = 0 with `recompute`, δ ≡ 0 by construction.
     - recon = episode by construction.
     - They gate the analysis (if they fail, results are withheld) but are not counted as
       confirmed predictions.
  2. **P3's ordering "token largest" and P6 are near-guaranteed when drift ≫ ε.** They are
     reported but not counted as evidence for the theory.
  3. **P5 is made testable.** The confirmatory version is a Spearman *within* each
     representation (turn, random, fixed16 separately), across (dataset, lr, k ≥ 1, mode).
     - Pass: ρ > 0.8 in each of the three.
     - The pooled-across-representations Spearman is still reported, labelled weak (the
       token representation dominates it).
  4. **P7 is de-confounded.**
     - Restricted to episodes with ≥ 2 turns and A ≠ 0.
     - Spearman is computed separately for A > 0 and A < 0.
     - Pass: ρ > 0 in both strata.
     - The unrestricted version is reported, labelled confounded (one-turn episodes have
       zero discrepancy by construction and are all successes).
  5. **Decision rules for the quantities that matter.** These are fixed now and were
     previously "no prior". Per (dataset, lr, k ≥ 1, mode, representation R):
     - **Noise reference:** N_mb, the micro-batch standard-error estimate from the baseline
       job (item 9). The halves N is reported as a check.
     - **material per step:** D_R ≥ N_mb;
     - **negligible:** D_R < 0.1·N_mb;
     - **sub-noise:** otherwise.
     - **Coherence:** let excess = mean off-diagonal cos(Δ_k, Δ_k′) − mean off-diagonal
       cos(g0_k, g0_k′), over k, k′ ≥ 1, with Δ = g_turn − g_0.
       - **coherent** if excess ≥ 0.1;
       - **incoherent** if excess < 0.1.
       - The g0 baseline comes from the baseline job.
     - **Horizon:** for sub-noise coherent bias, the number of steps at which accumulated
       bias equals accumulated noise is T\* = (N_mb/D_R)². It is reported, and flagged
       "practically relevant" if T\* ≤ 100.
  6. **Realism band for drift.**
     - **Primary band:** an episode-unit zeroed-token fraction (recompute mode, k ≥ 1) in
       [0.05, 0.30]. The GSPO paper reports clipped-token fractions of the order of 0.15
       for GSPO. This is from memory: the paper could not be re-checked in this session,
       because arxiv.org is blocked.
     - **Labels:** points below the band are labelled under-drifted, points above it
       over-drifted.
     - **Conclusions about practice** use in-band points only. All points are still
       reported.
     - **Also reported per k, from the saved arrays:**
       - the k3 KL estimate;
       - the per-token |δ| distribution;
       - the number of A ≠ 0 episodes per minibatch (the effective batch).
  7. **`rollout` mode is labelled.**
     - Its sampler is bf16 GPT-2 with a KV cache. GPT-2's response-position logits reach
       ±150–310 (review S2-7), so bf16 logit quantisation is far coarser than in a modern
       model.
     - Every `rollout` number is reported next to the k = 0 per-token δ statistics (from
       the arrays).
     - It is **not** evidence about production bf16-trainer vs bf16-engine pipelines.
  8. **Pseudo-replication.** There is one rollout batch per dataset, so conditions are not
     independent replicates. No p-value is computed across conditions; patterns are
     described, not tested.
  9. **Baseline job** (`replay.py baseline <dataset> <lr>`, added to the chain after the
     numerics run).
     - It re-runs the same deterministic optimizer trajectory, computing only the episode
       reference gradient.
     - It records N_mb, the halves N, the g0 norm and cos(g0_k, g0_k′).
     - **Replication check:** the baseline's g0 norm and halves N must match `run()`'s to
       relative 1e-6. If they do not, N_mb and the coherence baseline are labelled
       approximate.
     - Smoke-tested on a tiny randomly initialised GPT-2 before use (it checks only that
       the code runs).
- **2026-12-17 ~16:25 UTC: deviation 3 (compute only), decided before any replay result
  existed.** At this time `replay_full_1e-5.log` had no completed point.
  - **Why:**
    - py-spy shows `full 1e-5`, k = 0, at about 64% after 45 min of wall time. That is
      about 70 min per point, so the four runs would take about 19 h, plus about 4 h of
      baseline jobs, on this 4-CPU machine.
    - The cost is dominated by the 12 non-reference parameter-gradient backward passes
      (6 representations × 2 old-modes).
  - **Change** (`E4_PARAM_MODES=recompute E4_CHUNK=6`), for the remaining runs (`full 1e-6`,
    `compact 1e-5`, `compact 1e-6`) and their baseline jobs:
    - Parameter-space metrics (D, C, ‖g‖, N, coherence) are computed for the `recompute`
      old-mode only.
    - Credit-space metrics (D_c, clip mismatch, mismatch share, zeroed fraction, drift
      statistics) and the saved arrays are still computed for **both** modes, in every
      run.
  - **What survives:**
    - `full 1e-5`, already running, keeps the original design in full. Parameter-space
      `rollout`-mode numbers therefore exist for that one condition.
    - Amendment 1 (item 7) had already labelled `rollout` mode as not evidence about
      production pipelines, so this drops no measurement that a conclusion about practice
      depends on.
  - **Order** of the remaining runs: `compact 1e-5`, then `full 1e-6`, then
    `compact 1e-6`. Dataset is compared at equal lr first.
  - **Equivalence check:** on a tiny randomly initialised GPT-2 (2 minibatches), the
    recompute-mode metrics of the new code with `E4_PARAM_MODES=recompute E4_CHUNK=6`
    were compared with the original two-mode code, to check they are bitwise identical.
    Result recorded below.
  - **Cost estimate:** about 192 instead of 512 forward-equivalent units per point, i.e.
    about 25–35 min per point.
  - **Equivalence check result** (tiny random GPT-2, 2 minibatches; script in the
    scratchpad, logic recorded here):
    - All 160 shared recompute-mode values are identical between the two code paths,
      including `update_grad_norm` and the coherence matrix. The only "difference" is
      `icc_turn` = NaN vs NaN at k = 0, where δ ≡ 0.
    - The reduced run has credit-space keys only for `rollout`, as intended.
  - **Chain** replaced by `scripts/chains/e4_chain3.sh`. It waits for the running
    `full 1e-5` process without touching it, then runs the remaining conditions,
    `numerics full`, and the baseline jobs. `full 1e-5`'s baseline runs with both modes.
- **2026-12-17 ~17:00 UTC, deviation 4 (execution only).**
  - **What happened:** the container rebooted (`uptime` 0 min at 17:00:33). The reboot
    killed the `full 1e-5` re-run and chain3.
    - That re-run was pid 5438, started 15:35:19, still inside k = 0 after 85 min. It
      wrote no JSON and no arrays.
    - Its log, which holds only library warnings, is kept as
      `results/aborted_run1/replay_full_1e-5_run2_killed_by_reboot.log`.
    - No E4 result from any point has been seen.
  - **Change: resumable runs.**
    - `run()` and `baseline()` save an atomic checkpoint after each point's optimizer
      step: model, Adam state, the report so far, the bias-coherence deltas and the
      θ0 log-probs.
    - A restarted process resumes after the last saved point.
    - On resume, the θ0 log-probs are recomputed and asserted bitwise equal to the
      saved ones.
    - The checkpoint is deleted when the run's JSON is written.
    - The computation itself is unchanged: eval mode, no dropout, no global RNG.
  - **Check:** `test_resume.py` (tiny random GPT-2, 3 minibatches, numbers not results).
    A run killed after the k = 1 checkpoint and then resumed gives JSON identical to an
    uninterrupted run, for both `run` and `baseline`. Its per-point arrays (current
    log-probs and all credit vectors) are bitwise identical too.
  - **Design unchanged from deviation 3:**
    - `full 1e-5` keeps both old-modes in parameter space.
    - The other three runs and their baselines are recompute-only in parameter space.
    - The order is the same.
  - **Chain:** `scripts/chains/e4_chain4.sh`. It skips any condition whose JSON exists and
    resumes interrupted ones, so it can be re-launched after another reboot. Started
    17:05:50 UTC.
- **2026-12-17 ~17:36 UTC (commit eb46ea9): environment limitation found while building E6. No change to
  E4's design or runs; no E4 replay result had been read** (`grep -c "done at"` on
  `replay_full_1e-5.log` = 3, progress lines only).
  - `game.sample_turn` ends a turn at the first newline token once the turn's text contains
    *any* digit. Most turns therefore end after the "Thought:" line, before the model writes
    its "Guess: N" line. `parse_guess` then falls back to the first integer in the text,
    which is often a number the model was restating ("It is below 9. Let me try 2." →
    guess 9).
  - Counted on the collected data, by decoding each turn's response tokens:

    | dataset | episodes | success | turns | turns with "Guess: N" | turns without it, ≥ 2 numbers |
    |---|---|---|---|---|---|
    | full | 256 | 0.211 | 1163 | 119 (10.2%) | 916 |
    | compact | 256 | 0.184 | 1166 | 220 (18.9%) | 411 |

  - **What this does and does not affect.** E4 is a fixed-data replay of the loss on real
    sampled tokens, and the reward is still a deterministic function of those tokens. The
    storage-unit measurements (credit and gradient differences between representations of
    the same data) are therefore unaffected in kind. What is weakened is the claim that the
    data come from a sensible agent task: the effective "action" is usually the first number
    mentioned, not the stated guess. Any reading of E4 as evidence about *agent* training
    must carry this caveat.
  - E6 (Qwen2.5-0.5B-Instruct) fixes the stop rule before its collection (E6 PROTOCOL,
    amendment 1).
- **2026-12-17 18:16:31 UTC: E4 paused for E6 (scheduling only; no E4 result read).** The
  chain and the `compact 1e-5` replay were stopped right after the k = 0 checkpoint
  (written 18:16:27; k = 0 took 2378 s). Reason: E6's Qwen replay needs most of the
  14.3 GB memory limit of this environment (E6 PROTOCOL, memory deviation). E4 resumes from
  this checkpoint with `scripts/chains/e4_chain4.sh` after E6, under the deviation-4
  mechanism, which a test shows gives bitwise-identical results after resume.
- **2026-12-17 ~18:45 UTC: note from E6, no change to E4.** E6's real-model check
  (`experiments/e6_qwen_replay/results/determinism_real.txt`) found the fp32 floor of
  D_turn at δ ≡ 0. On Qwen2.5-0.5B, with 8 episodes, it is 2.6e-5: rounding inside the
  backward pass, measured against a small ‖g_ep‖. E4's P1/P2 gate stays at 1e-4, as written in
  amendment 1. No E4 P1 value has been read. If P1 lands between 1e-5 and 1e-4, this is the
  known cause. Above 1e-4, the gate fails as written.
- **2026-12-17 19:46 UTC: E4 paused again, no change to E4.**
  - E4 resumed automatically at 19:43:19, after E6's preregistered passes. It was stopped
    at 19:46:17 so that E6's exploratory arm (E6 amendment 3) can run alone.
  - About 3 minutes of compact 1e-5 k = 1 were lost. It resumes from the k = 0 checkpoint
    (18:16:27).
  - No E4 result has been read.
- **2026-12-17 22:23 UTC: container reboot, chain relaunched; one interim number seen
  (disclosure).**
  - E4 resumed at 20:18:48 after E6's exploratory arm. The k = 1 checkpoint of compact 1e-5
    was written at 20:24. The container then stopped; at 22:23 it had just rebooted (uptime
    1 min) with no E4 process alive. `scripts/chains/e4_chain4.sh` was relaunched at 22:23
    and resumes compact 1e-5 from the k = 1 checkpoint (deviation-4 resume mechanism).
  - **Blinding breach.** While checking whether the chain was alive, I printed the tail of
    `replay_compact_1e-5.log`. It showed the progress line for compact 1e-5 k = 1:
    recompute-mode D(turn) = 0.1777, N = 0.596. No other E4 result has been read: no JSON,
    no array file, no other log line. Nothing in E4's protocol, metrics or analysis changes
    because of it. Analysis waits until all conditions finish, then runs the scripts
    committed before the run. From now on, chain liveness is checked only with `ps` and
    `chain.log`, never with replay-log tails.
- **2026-12-17 23:53 UTC: run complete; analysis as committed (closing note).**
  - `scripts/chains/e4_chain4.sh` finished at 23:53:31, every job with exit 0
    (`chain.log`).
  - The raw outputs were committed first (a4864de, 23:54). The analysis ran after that.
  - Analysis scripts, unchanged since before any replay output existed:
    - `analyze.py`, last changed in c7bf392 (16:30);
    - `verl_on_arrays.py`, last changed in 09b0be5 (15:25).
  - Their outputs were committed in 43c1e63 (23:55).
  - The number seen by accident at 22:23 (D(turn) = 0.1777) is the final value of that
    point (0.178). The analysis did not use it.
  - Analyses written after the results were read are labelled exploratory, in their own
    files:
    - `explore_e4.py`: trivial-predictor baseline and partial-coherence horizon (e89a366);
    - `clip_direction.py`: direction of clip-decision flips (308cc5a).
