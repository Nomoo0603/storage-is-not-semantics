# E6: storage-unit replay on Qwen2.5-0.5B-Instruct (preregistered)

Written 2026-12-17 ~17:25 UTC. Committed before any Qwen rollout was collected and before any
real-model gradient was computed. Only a tiny randomly initialised Qwen2 had been run
(pipeline smoke test, scratchpad); those numbers are not results.

## Question
On a modern instruct model, with real sampled multi-turn trajectories and real optimiser
drift, compare two objectives:
- **declared:** episode-level GSPO;
- **step-wise:** the same tokens stored as one row per turn. This is what verl, slime and
  SkyRL compute under step-wise storage (NOVELTY #2, #18).

The two share the same tokens, conditioning contexts, positions, old log-probs, rewards,
advantages, trainable tokens and per-episode token weights. Only the ratio unit differs.

E6 asks:
1. How often do clip decisions differ between the two?
2. How large is the parameter-gradient difference, relative to minibatch noise?
3. Does the difference point in a consistent behavioural direction?

**Why E6 exists:** E4 runs on GPT-2 124M. Adversarial review 1 flagged that GPT-2's logit
scale is atypical and that its sampler proxy is not credible. E6 is the smallest credible
modern model this machine can afford. It uses a reduced design, because of CPU memory: a
0.5B model's Adam state alone is about 6 GB.

## Fixed design
- **Model:** Qwen2.5-0.5B-Instruct, `model.safetensors` sha256
  `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
  - Fetched from ModelScope; the hash equals the Hugging Face LFS hash.
  - The trainer runs in fp32 on CPU, 4 threads.
- **Environment:** E4's secret-number game, `full` context policy (`qgame.py`).
  - Prompts, rules, turn limit (5), turn length (48 tokens) and temperature (0.7) are
    E4's.
  - The turn stop test reads the decoded text, because Qwen's BPE merges newlines.
  - Each turn conditions on the whole history, so an episode is one logical token
    sequence. Turn rows are therefore a storage choice relative to the declared episode
    objective, even though turns are semantic boundaries of the interaction.
- **Rollouts:** 16 groups × 8 = 128 episodes. Group g has secret 1 + g mod 10, and each
  episode has its own seed.
  - Exact sampling: no top-k or top-p.
  - The sampler dtype is bf16, like an inference engine. If the timing check shows bf16
    sampling is unusable on this CPU, the sampler is fp32; the choice is recorded in each
    episode and in this file before collection.
- **Advantages:** GRPO group-normalised episode reward (E4's `advantages`).
- **Batching:** one rollout batch, shuffled once (seed 0) into 4 minibatches of 32
  episodes; micro-batches of 4 episodes (8 per minibatch).
- **Trainer updates (pass 1):** E4's trainer.
  - The loss is episode-unit GSPO, with ε = (3e-4, 4e-4) and per-episode token-mean
    weighting, and old = θ0 fp32 recompute.
  - Optimiser: Adam (0.9, 0.999, eps 1e-8), with grad-norm clip 1.0.
  - Learning rates: 1e-6 and 1e-5, each a separate trajectory.
  - Measurement points k = 0..3 (minibatch k at θ_k).
- **Old-modes:**
  - `recompute`: θ0 fp32 log-probs, the verl default of recomputing old log-probs. Used
    in credit space and parameter space.
  - `rollout`: the sampler's log-probs, i.e. bypass mode. Credit space only.
- **Representations, credit space:** episode, turn, random (same number of cuts as turns,
  E4's seeds), fixed16, token (GSPO ε), recon (the correction), and ppo_token (ε 0.2/0.28).
- **Parameter space** (recompute mode; full gradient over all parameters, embeddings
  included):
  - g_ep and g_turn;
  - N_mb, the minibatch noise from the 8 micro-batch gradients (E4 amendment 1 formula);
  - two behaviour directions, each a score-function (REINFORCE) gradient on the
    minibatch:
    - u_succ: credits (r − r̄)/B, i.e. towards success;
    - u_short: credits −(n − n̄_succ)/B on successful episodes and 0 elsewhere, i.e.
      towards fewer turns among successes.
- **Two passes**, for memory:
  - pass 1 saves θ1..θ3;
  - pass 2 measures at each θ_k.
  - Replication check: pass 2's ‖g_ep‖ at k ≤ 2 must equal pass 1's within 1e-5
    relative.

## Gates (exact; failure means a bug, and no result is interpreted until it is fixed)
- **G1:** prefix-shared vs full forward on 2 episodes: max |Δ log p| ≤ 1e-4 and gradient
  relative difference ≤ 1e-4.
- **G2 (P1 of E4):** at k = 0 in recompute mode, δ ≡ 0. Every GSPO representation then gives
  D_c ≤ 1e-5, clip mismatch 0, and D_turn ≤ 1e-5. The smoke test on a random tiny Qwen2 gave
  D_c ≈ 6–7e-7 at k = 0 (fp32 rounding); the threshold was set with that in view.
  *Amended 2026-12-17 ~18:40, before any pass-1 or pass-2 output (amendment 2 in the deviation
  log): the D_turn bound is now 1e-3. The real-model fp32 floor at δ ≡ 0 is 2.6e-5. The D_c and
  mismatch bounds are unchanged.*
- **G3 (P2 of E4):** recon vs episode: D_c ≤ 1e-5 at every point and in both modes.
- **G4:** the replication check above.

## Predictions and decision rules (fixed now)
- **P3:** for k ≥ 1 (recompute), the turn-vs-episode clip mismatch among A ≠ 0 tokens is
  > 0. No prior on magnitude.
- **P4:** mismatch and D_c(turn) are larger at lr 1e-5 than at 1e-6 (at k = 3), and
  non-decreasing in k at fixed lr. If forced: monotone in 3 of 4 comparisons.
- **Primary decision**, per lr at k = 3 (the most drift within one rollout batch). D_turn
  is classified against N_mb:
  - **material** if D ≥ N_mb;
  - **negligible** if D < 0.1·N_mb;
  - **sub-noise** otherwise.

  Every classification is reported with the episode zeroed fraction and its position
  relative to the realism band [0.05, 0.30]. GSPO's Fig. 2 average is 0.15, verified in
  NOVELTY #1.
- **P5, `rollout` mode at k = 0** (on-policy, but bf16 sampler vs fp32 trainer):
  - No prior on magnitude.
  - Reported: the zeroed fraction and the turn-vs-episode mismatch.
  - If the zeroed fraction there exceeds 0.30, we say so: at GSPO's ε, training–inference
    mismatch alone would then dominate the clip in bypass mode on this model.
- **Behaviour screen.** This is a screening test, not inference.
  - For u ∈ {u_succ, u_short} it uses ratio = (Δ·u)/(g_ep·u), with Δ = g_turn − g_ep:
    the change, caused by storage, in the update's first-order effect on the behaviour,
    relative to the intended update's effect.
  - A "systematic preference" is reported only if all 6 values (k = 1..3 × 2 lrs) have
    the same sign *and* |ratio| ≥ 0.05 in at least 4 of them. Otherwise we report "no
    evidence of a systematic behavioural preference at this scale".
  - The 6 values come from one rollout batch, so they are not independent replicates.
- **Per-episode analysis (as E4 P7):** this checks whether the per-episode credit
  discrepancy rises with the number of turns.
  - It is a Spearman correlation over episodes with A ≠ 0 and ≥ 2 turns, computed
    separately by advantage sign.
  - It is reported as descriptive.

## What would be surprising or invalidating
- A gate failing.
- D ≥ N_mb already at lr 1e-6: storage would matter at the smallest drift tested.
- Zero mismatch at lr 1e-5, k = 3: the drift would be too small to reach GSPO's ε on this
  model.

## Sample size and its limits
- **One rollout batch** (128 episodes) per condition. Conditions share the batch, so
  between-condition differences are not independent replicates.
- The noise reference N_mb is the within-batch sampling noise of a 32-episode minibatch
  gradient.
- No p-values are computed. The decision rules above are the whole confirmatory analysis.
- A 0.5B model, a toy game and CPU fp32 are not a production setup. The training-outcome
  question (level 3) is not addressed by E6.

## Stopping
- The run goes to completion: G1, then collection, pass 1 and pass 2 for lr 1e-6, then
  for lr 1e-5.
- It is not stopped early on any result.
- If compute runs out, whatever has completed is reported, and the missing conditions are
  named.

## Runtime and scheduling
- E6's passes need about 8–12 GB of RAM, and E4's `full 1e-5` run uses about 9 GB. E6 pass
  1 and pass 2 therefore run only after E4's chain has finished.
- Collection (sampling, about 1 GB per process) may overlap E4 with one process.
- Timing check: see the deviation log, filled in before collection.

## Deviation log
- **2026-12-17 ~17:36 UTC (commit eb46ea9): amendment 1 (environment), made before any E6 rollout was
  collected.**
  - **What had been seen.** Model download verified: 988,097,824 bytes, sha256 as above. A
    functional check sampled 2 episodes with the real model (bf16, seeds 1–2, secrets 3 and
    7; discarded, not in the dataset). From the second turn on, every turn ended at
    "It is below 7. I will try 4.\n", before a "Guess:" line. The parsed guess was the
    restated 7.
  - **Cause.** The stop test inherited from E4 ends a turn at the first newline once the
    text contains *any* digit. E4's own data show the same effect: only 10.2% of `full`
    turns contain a "Guess: N" line (E4 PROTOCOL, deviation log, 17:36).
  - **Change.** A turn now ends at a newline once the text contains `Guess:\s*\d`, or at
    48 tokens (unchanged). `parse_guess` is unchanged: it reads "Guess: N" first, and falls
    back to the first integer only for capped turns.
  - **Check after the change.** 3 episodes, seeds 901–903, also discarded. Every turn but
    one ended after its "Guess: N" line, and 2 of 3 succeeded. One turn hit the 48-token cap
    while starting a new game, and the parser fell back to the first integer.
  - **Consequence.** E6's environment differs from E4's in this rule, so E6 is not a
    same-environment replication of E4. Differences between the two cannot be attributed
    to the model alone.
  - **Sampler dtype: bf16.** Under E4 load, single-thread bf16 sampling took about 0.15 s
    per token with the KV cache, which is usable. Collection uses 1 process at nice 19,
    overlapping E4 (allowed above). E4's progress is checked for slowdown.
- **2026-12-17 ~17:52 UTC: scheduling deviation (no design change; no E6 result existed).**
  - E4's remaining runs before its baseline stage use `E4_PARAM_MODES=recompute` and about
    2 GB of RAM, and leave roughly one core idle. E6's passes therefore start after collection
    with **1 thread at nice 19** (`scripts/chains/e6_chain.sh`), instead of after E4.
  - **Yield rule.** While E4's `numerics full` or `baseline full` runs (about 9 GB), no E6 step
    runs. A step in progress is stopped and resumes from its last checkpoint. Resume was
    tested on the tiny model: interrupted and uninterrupted runs give identical JSONs and
    bitwise-equal θ_k and credit arrays (`smoke/README.md`).
  - Thread count and scheduling change only wall time and fp32 summation order, not the
    design. Every step records its thread count in `chain.log`. Steps that resume after a
    yield use 4 threads, so different k of one pass may differ in summation order.
    The replication check G4 (‖g_ep‖ equal to 1e-5 relative between passes) bounds the effect.
- **2026-12-17 ~17:53 UTC: clarification of P4, before any E6 result (commit 135a400).**
  "3 of 4 comparisons" was ambiguous. The four comparisons, fixed in `analyze_q.py`, are:
  1. turn-vs-episode clip mismatch among A ≠ 0 tokens is larger at lr 1e-5 than at 1e-6 (k = 3);
  2. D_c(turn) is larger at lr 1e-5 than at 1e-6 (k = 3);
  3. at lr 1e-6, both quantities are non-decreasing over k = 1, 2, 3;
  4. the same at lr 1e-5.

  P4 holds if all four hold, and is "partial" with 3 of 4. `analyze_q.py` also implements the
  gates (G1–G4; if any fails, every other section is withheld), the primary decision, P3, P5,
  the behaviour screen and the per-episode table, exactly as written above. It was exercised
  only on the tiny-model smoke outputs.
- **2026-12-17 ~18:20 UTC: memory deviation; the 17:52 scheduling deviation is reverted. No
  E6 result existed.** The replay log showed only "[traj lr1e-06] step k=0 at 402s".
  - **What happened.** At 18:09:02, pass 1 (`traj 1e-6`) was killed by the kernel's
    out-of-memory killer at 8.4 GB anon-RSS. The cause was the memory-cgroup limit of all
    processes run here: 14,338,228,224 bytes (`memory.limit_in_bytes`), not the machine's
    16 GB. E4's compact replay held about 6 GB at the time, and E4 was not affected.
  - **Why it would fail alone too.** Pass 1's peak is about 14.5 GB: model 2 + Adam state 4
    + accumulated gradient 2 + `autograd.grad`'s full-size output 2 + activations of a
    4-episode forward (about 4.5). That exceeds the limit.
  - **Change in `grads_over_mbs`.**
    - Each parameter's gradient is added to the flat accumulator by a post-accumulate-grad
      hook and freed at once.
    - Each 4-episode micro-batch runs as forwards of 2 episodes (`E6_SUB=2`).
    - The micro-batch gradient is the same sum; only the fp32 summation order changes.
    - The old function is kept as `grads_over_mbs_ref`.
    - Checks (`smoke/validate_accum.py`, `smoke/README.md`): on the tiny model, the relative
      gradient difference is 1.3e-7 and the micro-batch norm sum differs by 4.7e-9. Smoke and
      resume tests pass again. The real-model check is recorded below before pass 1 restarts.
  - **Scheduling.** E6 runs alone with 4 threads. E4 is paused right after its next
    checkpoint (compact 1e-5) and resumed after E6. E4's design is unchanged and it resumes
    from the checkpoint (deviation 4 mechanism).
  - **Restart.** The killed run's files (θ0 log-probs computed at 1 thread, θ1, state) are
    moved to `results/aborted_oom/` and pass 1 restarts from scratch at 4 threads. Every
    pass then uses one implementation and one thread count.
- **2026-12-17 ~18:40 UTC: memory deviation 2 and amendment 2 (G2 bound). No E6 result
  existed.** `results/` held `equiv.json` (G1) and the aborted run's files in
  `results/aborted_oom/`. There was no `traj_*`, `measure_*` or checkpoint file. Nothing is
  running.
  - **The real-model check promised at 18:20 failed, and showed the 18:20 change was not
    enough.**
    - `validate_accum.py real 8`, in its first version, was itself OOM-killed at 13.94 GB
      anon-RSS. It held both implementations' results at once.
    - `smoke/mem_probe.py 8` measured sweep 1 (`E6_SUB=2`, credits ep and turn, buffer for
      the micro-batch norms) on the first 8 episodes of minibatch 0 (responses ≤ 121 tokens).
      Peak: 13.01 GB.
    - `smoke/mem_act.py` measured minibatch 3's two longest episodes (response suffixes 257
      and 203 tokens). Activations and backward temporaries, beyond the model and one
      accumulator: 4.22 GB with one episode per forward, 5.03 GB with both.
    - So sweep 1 on minibatch 3 would reach about 2.74 + 6 + 5 ≈ 13.8 GB. Pass 1 at k ≥ 1
      would reach about 2.74 + 4 (Adam) + 2 + 4.4 ≈ 13.1 GB. Both are too close to the
      14.34 GB limit.
  - **Changes (memory only):**
    1. **Pass 1.** After each step, Adam's moment vectors are saved to disk and freed. The
       next step loads them only after its gradient is complete. The resume state now holds
       the log and k; the model comes from the `theta_<tag>_k<k>.pt` file.
    2. **Pass 2.**
       - g_ep (sweep 1a) and g_turn (sweep 1b) are computed in separate sweeps. This costs
         one extra forward per micro-batch.
       - g_ep and δ = g_turn − g_ep stay on disk during sweeps 2–3 and are read back one at
         a time for the dot products.
    3. **Sub-batches by token budget.** Consecutive episodes of a micro-batch share a
       forward while (count × longest response suffix) ≤ 300 tokens (`E6_TOK`). A longer
       episode runs alone. This replaces the fixed pairs.
  - **Checks** (commands and outputs in `smoke/README.md`; real-model outputs in `results/`):
    - **Changes 1–2 alter no number.** `smoke/compare_prev.py` runs the current code with
      sub-batches forced to the previous fixed pairs, against commit 365bdee, on the tiny
      model. The traj and measure JSON are identical (apart from timing and the new
      peak-RSS fields). θ1–θ3 and all credit arrays are bitwise equal.
    - **Change 3 vs the reference** (`validate_accum.py`):
      - tiny model, one episode per forward: relative gradient difference 1.5e-7;
      - tiny model, groups of 3 + 1: 1.1e-7;
      - micro-batch norm sums agree to 7e-9.
    - **Real model** (`results/validate_accum_real.txt`): the two micro-batches of
      minibatch 3 that hold its longest episode, with sub-batches [57, 105] [82] [257] and
      [90, 57] [105, 105].
      - Peak in the sweep-1a configuration: **10.95 GB** (limit 14.34).
      - Relative difference from the reference: 2.2e-5, cosine 1 − 2.5e-10. This is the
        same order as G1's 1.4e-5: fp32 kernels give slightly different sums for
        different batch shapes.
    - Smoke and resume tests pass.
    - Pass 1 records `peak_rss_GB` per step, and pass 2 per k.
  - **Amendment 2: the G2 bound on D_turn.** `smoke/determinism_real.py`, output in
    `results/determinism_real.txt`. Setup: θ0, first 8 episodes of minibatch 0, old =
    current, so δ ≡ 0.
    - g_ep is bitwise identical across two runs, so the sweeps are deterministic.
    - c_turn and c_ep differ by at most 2.1e-9 (relative 4.4e-7). That is the rounding of
      each unit's mean.
    - D_turn = **2.6e-5**. But the gradient of the credit difference alone,
      ‖Jᵀ(c_turn − c_ep)‖ / ‖g_ep‖, is 5.4e-7. The cosine between g_turn − g_ep and that
      gradient is 0.018.
    - So D_turn here is not the credit difference carried through. It is fp32 rounding
      inside the backward pass, which the 4e-7 credit perturbation re-rolls. It is measured
      against ‖g_ep‖, which is small because advantage-weighted episode gradients cancel.
    - The 1e-5 bound came from the tiny model (7e-7) and is below this floor.
    - **New bound: D_turn ≤ 1e-3 at k = 0.**
      - This is 38× the floor measured on 8 episodes.
      - It still sits far below the effects E6 measures. On the tiny model at k ≥ 1,
        D_turn is 0.64–0.97, and the "negligible" threshold is 0.1 · N_mb. A replay bug
        that mixes up units, normalisation or credits would show up at that scale, not at
        1e-3.
      - D_c ≤ 1e-5 and clip mismatch = 0 are unchanged; they are exact in credit space.
    - **Disclosure:** this check uses 8 of the 32 episodes that G2 itself uses at k = 0.
      The bound was set with a 38× margin, not fitted to that value.
    - **Consequence for reading results:** a parameter-space D below about 1e-4 is at the
      fp32 floor and cannot be told apart from 0. The decision rules (D against N_mb) are
      unchanged.

- **2026-12-17 19:46 UTC: amendment 3, an exploratory arm. It was decided after the
  preregistered results had been read** (`results/E6_RESULTS.md`, commit d350322).
  - **Why.** Every k ≥ 1 condition is outside the realism band.
    - The episode-unit zeroed fraction among A ≠ 0 tokens is 0.42–0.79; the band is
      0.05–0.30.
    - In rollout mode at k = 0, the bf16/fp32 mismatch alone zeroes 0.60.
    - So the preregistered decision ("sub-noise" at both learning rates) describes a regime
      with far more clipping than GSPO reports.
  - **The arm.** One more learning rate, chosen so that the recompute-mode clip rate falls
    in the band. Everything else is unchanged: data, θ0, the 4 minibatches, Adam, the code
    and its memory layout.
  - **Selection rule** (fixed now, before any run at a new learning rate):
    - Run pass 1 at lr 1e-8. Its log gives the episode zeroed fraction at θ1 and θ2.
    - If both are in [0.05, 0.30], run pass 2 at 1e-8.
    - If the θ2 value is above 0.30, use 3e-9 instead. If the θ1 value is below 0.05, use
      3e-8 instead.
    - At most one replacement. The replacement is measured whatever its zeroed fractions.
      Every pass-1 run is reported.
    - Why 1e-8: Adam's first steps move each parameter by about lr, so token drift scales
      with lr. At 1e-6 the token δ std at θ1 was 0.24. For clipping in the band, an
      episode's mean δ must be of the order of ε = 3e-4.
  - **Analysis.** The same tables and the same D-vs-N_mb rule, in `results/E6_EXPLORATORY.md`
    (`explore_q.py`). It is labelled exploratory everywhere and does not replace the
    preregistered decision.
  - **What it is not.** 1e-8 is not a realistic learning rate; the arm matches the clip
    rate, not the learning rate. Short episodes need tiny drift here because an episode's
    ratio averages δ over about 70 tokens, where GSPO's math responses have thousands. A
    mean of fewer tokens is noisier, so the same ε clips more. That is the storage-unit
    mechanism itself, one level up.
  - **Scheduling.** E4 was stopped at 19:46:17, about 3 minutes into compact 1e-5 k = 1. It
    resumes from its k = 0 checkpoint (deviation 4 mechanism) after this arm.
