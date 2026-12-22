# Research log: representation dependence in agentic RL post-training

Chronological. Each entry says what was done, what was found, and what changed in our
beliefs. Negative results are kept. The bug-benchmark phase is logged separately in
`benchmark/LOG.md`.

## 2026-12-17

### R1. Reassessment of the project (reviewer's claims, checked independently)
| reviewer's claim | our check | verdict |
|---|---|---|
| The engineering is strong | Adapters run unmodified framework code at pinned commits; the counterexample reproduces in all 7 GSPO modes of 5 frameworks (`experiments/counterexample/raw.txt`) | Agree |
| Scientific novelty is limited | The qualitative GSPO-follows-the-row observation is in SkyRL #1278. Linear weighting is in verl #7580 and OMA. The move-the-cut test is in verl #8984 (NOVELTY.md) | Agree |
| The benchmark is insufficient as the central contribution | 6/8 is retrospective. The baseline is structurally blind. Held-out catches are one defect class twice. A3 = A2 on held-out (benchmark/LIMITATIONS.md) | Agree. The benchmark is demoted to supporting material |
| The GSPO segmentation result is the most promising | It is the only item where an open question remains: the nonlinear part, its magnitude, and whether it is fixable | Agree, with the caveat in R4 |
| Pivot to "representation silently changes the effective algorithm" | Adopted as the central question | Adopted |

### R2. Finding 008 timeline (correction)
- The CodeRabbit review comment on verl #8754 (2026-12-15T02:05:39Z, head `87f3499d`)
  identified the defect about 14.5 h before our write-up.
- The earlier narrative, "found independently upstream within a day", had the order wrong.
  It was corrected in the finding, findings index, README, review packet, LOG, NEXT and
  the site template (local build only, not deployed).
- Evidence: `findings/raw_coderabbit_timeline.txt`.
- Our discovery was targeted, agent-assisted code reading, not the automated harness.

### R3. Counterexample verified (constructed example)
- Exact arithmetic, autograd and finite differences in float64/float32, and 7 framework
  modes all agree.
- bf16 removes the sign flip.
- In full tabular parameter space the two partitions' gradients are orthogonal, not
  opposite.
- **Belief change:** this is a demonstration that identical diagnostics can hide
  different updates. It is not evidence of prevalence.

### R4. E3: E1's gap was a calibration artefact (synthetic, preregistered)
- Equal-budget tuning of (lr, ε) erased E1's −0.0376 gap:
  - tuned E − A* = −0.0006 [−0.0016, +0.0004];
  - AUC −0.0038 [−0.0048, −0.0029].
- Clip-rate matching alone closes about 88%.
- In this toy, clipping never helps, so it cannot address the regime that matters.
- **Belief change:**
  - "Segment storage hurts learning" is withdrawn as a claim.
  - "Storage silently moves the optimal ε" is what survives.
- Also: all tuned configs sat on grid edges even after the one allowed extension
  (reported).

### R5. Mechanism model (E3, pre-declared secondary)
- The unit-mean variance follows σ²(1+(k−1)ρ)/k.
- The zeroed fraction is predicted to within 0.01–0.03 from (μ, σ², ρ).
- In the tabular toy ρ ≈ 0.
- This motivated THEORY §4, the drift-heterogeneity account.

### R6. Theory written (THEORY.md)
- Elementary results:
  - credit vs gradient vs Adam update;
  - characterisation of storage-invariant objectives (additivity under concatenation);
  - on-policy invisibility.
- **Proposition 4:** no detached reweighting restores a clipped sequence-ratio objective.
- **Proposition 5:** an exact 2-scalar sufficient-statistic correction.

### R7. Correction implemented in verl (patch + 48 tests)
- The patch is opt-in (`episode_log_ratio`) and leaves the default path bitwise
  unchanged.
- The tests call verl's real `compute_policy_loss_gspo` and include a 2-rank gloo
  all-reduce.
- Trainer wiring is not done (stated in `correction/README.md`).

### R8. Real-model data (E4)
- GPT-2 124M weights came from the legacy HF S3 bucket (sha256 recorded), because
  huggingface.co is blocked here.
- Environment: secret-number game, 5 turns, verifiable reward.
- **Pilot problems:**
  - At temperature 1, GPT-2 ignored the format.
  - With a single few-shot game, it copied the guesses.
  - Fix: temperature 0.7 (the trainer uses the same) and two diverse few-shot games.
  - These pilots (14 episodes) are exploratory and excluded from the data.
- Collected 2 × 256 episodes:
  - full history: 21% success, 25/32 groups with mixed reward;
  - compacted: 18%, 22/32.
- Median turn length is about 10 tokens, with about 4.5 turns per episode.

### R9. Prior art (NOVELTY.md)
- 17-row ledger.
- polgrad 0.2.1 source inspected: no multi-row episode concept.
- OpenRLHF #1249 identified as the later fix of our held-out bug df78645.
- TrainCheck, TTrace and µPRL placed.

### R10. Testing contribution measured (EXPERIMENTS.md T1)
- Five simple tests on one fixed batch catch 7/12 historical bugs. polgrad 0.2.1 catches
  2/12, which is all of the 2 inside its scope. The harness catches 9/12, and A1 ∪ five
  tests catch 10/12.
- The harness adds no detection over a reference check plus five fixed tests.
- On live slime and SkyRL GSPO, move-the-cut passes on-policy and fails at σ = 0.05.
- Side fixes:
  - `git_head` now handles packed refs; it had reported "unknown".
  - The transformers_ga SUT hides `datasets` 5.2.0, which was installed after the v4 run.
    The harness rerun after that guard was stopped to free CPU for E4, so the
    reproduction was **not yet verified** at that point. It is now: R19 and
    `benchmark/results/rerun_2026-12-17/` give identical results except wall-clock time.

### R11. E4 restarted with a shared-prefix forward (protocol deviation, logged)
- The original run took 21 min per point.
- The shared-prefix forward was verified against the original:
  - log-prob difference ≤ 5.2e-5;
  - relative gradient difference ≤ 2.1e-5.
- A float32 cosine bug in the metric code was found and fixed before any metric was read.

### R12. Correction wired into verl's trainer-side loss entry point
- `ppo_loss` gains `gspo_ratio_unit='episode'` in co-location mode. It raises if an
  episode's rows are split across micro-batches.
- 26 new tests; 74/74 pass in total.
- Not done:
  - producing the fields in the data pipeline;
  - the extra-forward mode.

### R13. Adversarial review 1, and what it changed (2026-12-17)
The review was written by an AI subagent with no stake in the claims, and is stored
unedited at `reviews/ADVERSARIAL_REVIEW_1.md`. Each numeric claim it made was recomputed
from raw files before acting on it; all matched. It changed the following:
- **Withdrawn:**
  - **"Prop. 2 is an exact characterisation."** As stated it was false: the per-row token
    mean satisfies the condition but is not invariant. It is now restated, correctly, as
    a tautology.
  - **"Prop. 4: no detached per-row fix exists."** The proof is 0·w = 0. A detached
    *additive* shift of the old log-probs restores the episode objective, and is now
    verified in `minimal_repro.py` and through verl's `ppo_loss`. Prop. 4 is demoted to
    Remark 4 and removed from the novelty ranking.
  - **"Sequence-level rollout IS/RS is nonlinear."** These weights are detached. They are
    reclassified as type (ii), fixable per episode.
  - **"A storage change silently moves the optimal ε."** In E3's tuning data the
    reward-optimal ε is "no clip" for both units.
  - **"The unit effect is entirely a clip-rate effect."** D − A = −0.0046
    [−0.0054, −0.0037] remains after matching the clip rate.
  - **"The mechanism model fits."** The segment fit is near-circular, and the
    out-of-sample check is off by 2.7–3×.
- **Reframed:**
  - E3's primary endpoint is uninformative because of the ceiling; AUC is the
    informative contrast.
  - The T1 X arm is an ablation of the harness, not independent tests.
  - The FP accounting is asymmetric: with `post` as the fixed side, X would show 3 FPs
    (verified).
  - The rescaling bugs are constant within a run, so they matter only under grad clipping
    or mixed loss terms.
- **Fixed in code:** the correction now has the following, and 121 tests pass:
  - it refuses `seq-mean-*` aggregation and `rollout_is_weights`;
  - it requires `num_episodes` with a process group;
  - it all-reduces a row count and checks it against `expected_num_rows`;
  - it upcasts before subtracting;
  - new tests cover fp32, global-batch-info, coverage and the shift route.
- **Amended before results:**
  - **E3b:** the lr grid is extended to {0.2, 0.5} for all arms, plus a ceiling rule.
    Made with only the stage-1 progress counter seen.
  - **E4:** decision rules for D vs noise and coherence; P5 and P7 de-confounded; a
    realism band; `rollout` mode labelled; a baseline job for jackknife noise and a
    coherence reference. Made with no E4 result in existence (0 points completed).
- **Not addressed, and why:**
  - The review's main recommendation, a paired ≥1B-model training run in verl with
    bf16 vLLM/FSDP, needs GPUs. None is available here, and spending needs approval.
  - Its cheaper substitute, mismatch fractions from logged production GSPO multi-turn
    log-probs, needs data we do not have.
  - Both are written up as the decisive next experiment (DEFENSE.md).

## R14 (2026-12-17, ~16:30–17:20 UTC): reboot, E3b result, primary-source check, audit tool
- **Release hygiene:**
  - Session notes addressed to the owner (REPORT, REVIEW_PACKET, NEXT, blog draft) moved
    to `history/`, with an index. Second-person references were neutralised, and the
    edits are listed in `history/README.md`.
  - A scan of the full git history found no names, emails or credentials. The one
    exception is the GitHub noreply author of the initial README commit.
  - Test paths made portable; `scripts/setup_correction.sh` added. correction/ + tools/:
    148 passed; tests/: 30 passed.
- **New tool:** `tools/unit_audit.py`, a log-only row-vs-episode audit for GSPO.
  - Its credits equal verl's own `compute_policy_loss_gspo` within 1e-12 (27 tests).
  - Its intended use is DEFENSE §2's cheap substitute: running on a production team's
    logs. No capture hook is provided for any framework.
- **Container reboot at ~17:00:** it killed E4 (`full 1e-5` was still in k = 0) and the E3b
  screen.
  - E4 is now resumable. Resumed equals uninterrupted bitwise on a tiny model. Deviation
    4 is logged.
  - **Lesson:** E4's k = 0 took more than 85 min while it shared the 4 cores with E3b's
    worker processes, and about 10 min alone after the restart. CPU oversubscription,
    not the replay design, was the cost driver behind deviation 3. Concurrent CPU jobs
    are now scheduled so they do not overlap with E4.
- **E3b stage 1: no regime passed** (gaps +0.0005, +0.0010, +0.0009; criterion 0.02).
  - It stops as preregistered.
  - The toy track is closed: it cannot reach the regime where a trust region matters.
- **Primary sources** (arXiv and Hugging Face were allowed at ~17:05):
  - GSPO's ε and its Fig. 2 clip fractions (0.15 / 0.0013) are confirmed. The 15% figure
    behind E4's realism band had been from memory; it is now verified.
  - **HISPO's own paired bootstrap vs GSPO includes zero.**
  - **No published segment-ratio ablation isolates the unit:** A²TGPO, Glasseek's CM-GSPO
    and HISPO each change something else at the same time.
  - CompactionRL and Mosaic use token-level ratios, so the issue does not arise in them.
  - **ARLArena splits trajectories into single-turn samples on verl.** By storage, its
    reported "sequence-level clipping" result is turn-level. This is the clearest
    published case in which storage decided which algorithm was evaluated. *(Overstated;
    corrected in R15: their code was not inspected, so this is a question.)*
  - VeXact (2605.14220) makes the analogous claim from numerics: "TIM changes the
    effective optimization problem".
  - verl #9130 (open) is a layout-dependent Dr.GRPO scale.
- **Next:** E6, a replication on Qwen2.5-0.5B-Instruct (weights fetched from ModelScope;
  sha256 equal to Hugging Face's LFS hash), preregistered before any run. It is
  scheduled around E4 to avoid oversubscription.

## R15 (2026-12-17, ~17:20–18:00 UTC): E6 built, E4 environment flaw, site v2
- **Correction to R14.** ARLArena is a *question*, not an established case: we have not
  inspected their code or their verl version. It is now worded that way in NOVELTY,
  DEFENSE, the paper and OUTREACH Draft 6.
- **Qwen weights.** A resumed download overshot the true size: 998 MB written against the
  988,097,824 bytes ModelScope's API lists, so the file was corrupt. It was re-fetched in
  ranged 64 MB chunks, each size-checked. The sha256 then matched the Hugging Face LFS hash.
- **E4's game has a flawed stop rule. This is a negative finding about our own
  environment.** It was found by a 2-episode functional check of the E6 sampler, before any
  E4 result was read.
  - A turn ends at the first newline once the text contains any digit. So "It is below 7.
    I will try 4." ends before "Guess: 4", and the parser takes 7.
  - In E4's own data only 10.2% of `full` turns (18.9% of `compact`) contain a "Guess:"
    line.
  - E4's storage-unit measurement is unaffected in kind: it compares the loss on the same
    real tokens. But E4's data are a weak stand-in for an agent task. Recorded in E4's
    deviation log, the paper's limitations and the site.
- **E6 amendment 1**, before collection: a turn ends after a "Guess: N" line. On 3 fresh
  check episodes the game became sensible. The first 34 collected episodes have success
  0.47 and about 4 turns.
- **E6 infrastructure, all before any E6 result:**
  - atomic checkpoint writes;
  - an interrupt-and-resume test (bitwise identical);
  - a chain script that yields to E4's high-memory stages;
  - `analyze_q.py` (gates withhold everything on failure; P4's ambiguous "3 of 4" made
    explicit);
  - a scheduling deviation: 1 thread at nice 19 during E4's low-memory stages.
- **Site v2 (local, not deployed).** It is organised around the storage question. Every
  result number is parsed from a committed output. The E4/E6 renderers were written and
  tested on synthetic inputs before any result existed. The v1 harness site is kept in
  `history/site_v1/`.

## R16 (2026-12-17 18:09–18:41 UTC): E6 memory, and an fp32 floor that the preregistered gate did not allow for
- **E6 pass 1 was OOM-killed at 18:09**, while E4 was also running. The limit is the memory
  cgroup's 14.34 GB, for every process run here, not the machine's 16 GB.
- **The first fix was not enough, and its check failed.**
  - The 18:20 fix: hook-based accumulation and 2-episode forwards.
  - Probes on the real model put sweep 1 at 13.0 GB on short episodes. Minibatch 3's longest
    episodes would reach about 13.8 GB.
  - The promised real-model check was itself OOM-killed.
  - All of this is recorded, outputs included, in E6's PROTOCOL and `smoke/README.md`.
- **The second fix (memory only):**
  - Adam's moments sit on disk while a gradient is computed.
  - The ep and turn sweeps are separate.
  - The 2 GB vectors not in use stay on disk.
  - Forwards use a token budget.
- **Checks on the second fix:**
  - On the tiny model it is bitwise identical to the previous code: θ1–θ3, all credit
    arrays, both JSONs.
  - On the real model it peaks at 10.95 GB in the worst sweep.
- **Finding: in E6, a parameter-space D below about 1e-4 is noise.**
  - At δ ≡ 0 on the real model, two deterministic fp32 backward passes, with credits that
    differ by 4e-7, give gradients that differ by 2.6e-5 relative to ‖g_ep‖. The credit
    difference alone accounts for 5e-7.
  - ‖g_ep‖ is small because advantage-weighted episode gradients cancel, so rounding is
    magnified.
  - The preregistered G2 bound (1e-5, set from the tiny model) was below this floor. It was
    amended to 1e-3 before any pass-1 or pass-2 output existed. The check used 8 of the 32
    episodes G2 uses; that is disclosed.
  - E4's gate (1e-4) is unchanged. A note was added to E4's protocol before any E4 P1 value
    was read.
- **Relaunched at 18:41,** alone, at 4 threads. E4 stays paused at its compact 1e-5 k = 0
  checkpoint.

## R17 (2026-12-17 ~18:50 UTC): the ARLArena question, checked in code
- **Search.** arxiv.org was unreachable from this session. `gh search repos ARLArena`
  found `WillDreamer/ARL-Arena`, tagged ICML 2026.
- **What the code shows.** A shallow clone at a25a2a22, read without running anything. In
  the WebShop and ALFWorld GSPO scripts:
  - every environment step is stored as its own row;
  - the vendored verl 0.5.0.dev GSPO loss takes the ratio per row.

  So the "sequence-level" ratio is per turn there. The file:line chain and raw output are in
  `findings/009-arlarena-gspo-per-turn-ratio.md`.
- **What it is not.**
  - It is not a bug: the paper states the segmentation.
  - It is not a demonstrated effect on their result.
  - Whether this commit produced their runs is unknown.
- **Changes.** NOVELTY #18, DEFENSE, OUTREACH (the "Never claim" line and Draft 6), the
  paper and the site now cite the code, and say what is still unknown.
- **Noted in passing.** Their GSPO clip ranges are 3e-2/4e-2 (WebShop) and 3e-3/4e-3
  (ALFWorld), against GSPO's published 3e-4/4e-4.

## R18 (2026-12-17 ~19:00–22:40 UTC): E6 result, an exploratory arm, and what it means
- **E6 preregistered result: sub-noise at both learning rates.** At k = 3, D/N_mb = 0.63
  (lr 1e-6) and 0.53 (lr 1e-5). All gates passed; G2 needed the amended bound (1.47e-5 at
  δ ≡ 0, which the original 1e-5 would have failed). The numbers are in
  `experiments/e6_qwen_replay/results/E6_RESULTS.md` and EXPERIMENTS.md, E6.
- **What the preregistration got wrong.**
  - Every preregistered point is outside the realism band: GSPO's ε zeroes 42–79% of
    episodes after one Adam step. That is above both GSPO's reported ~15% and our band
    upper bound of 30%.
  - P4 (mismatch grows with drift) failed 0 of 4. Mismatch is not monotone: at lr 1e-5
    both units clip, so they agree more.
- **Amendment 3, decided after the results were read and labelled exploratory.** A
  clip-rate rule, fixed before the pilots, chose lr 3e-8 (the 1e-8 pilot was below the
  band at θ1). It reached the band at k = 1 only (25% zeroed); there D/N_mb = 0.64.
  Across all nine k ≥ 1 points, D/N_mb runs from 0.34 to 0.92 while token drift varies
  ~170×.
- **Mismatch model (THEORY §4), out of sample on E6's arrays, also exploratory.** Its MAE
  is 0.053, against 0.054 for a trivial predictor. So E6 does not validate it; it only
  fails to refute it. THEORY §4 now says so.
- **How I read it.** On this model and game, storing turns as rows behaves like an extra
  noise source of minibatch size. It is not a large deterministic bias, and it is not
  negligible. Whether it accumulates over a run is not measured.
- **Propagated to** the paper (section, table and abstract), README, site (local), DEFENSE,
  NOVELTY and OUTREACH. The E6 sentences are written to say "sub-noise, one batch", never
  "no effect".
- **E4.**
  - Paused twice for E6.
  - The container rebooted after 20:24. The chain was relaunched at 22:23 from the
    compact 1e-5 k = 1 checkpoint.
  - One interim E4 progress line was seen while checking liveness. This is disclosed in E4's
    PROTOCOL; analysis is unchanged. Liveness is now checked only through `ps` and
    `chain.log`.

## R19 (2026-12-17 ~22:25–23:10 UTC): release hygiene, two prior-art checks closed, ARLArena math/TIR
- **Release.** `RELEASE.md` and `scripts/make_release.sh` describe and build a proposed
  public tarball without git history. They publish nothing. `OUTREACH.md` (unsent drafts)
  is excluded. Status lines addressed to the owner ("needs your approval") were made
  neutral in public files. A dry run from the extracted tarball: `minimal_repro.py` passes;
  tests 19 passed and 11 skipped, tools 6 passed and 21 skipped. Every skip is a missing
  framework clone.
- **verl PR #9130, run, not cited from the page.** The minimal Dr.GRPO case through verl's own
  `ppo_loss`: −0.0625 (one micro-batch) vs −0.25 (split) at the merge base and at our pin,
  and equal at the PR head when the horizon is given. The PR's tests: 25 pass at the head;
  13 fail at the merge base (5 assertions, 8 `AttributeError`s on a flag the PR adds).
  Class (i), already known and already being fixed upstream: not ours.
- **ARLArena math/TIR, read.** One row per episode, tool outputs masked, ε = 3e-4/4e-4. So
  the ratio there is episode-level, while the WebShop/ALFWorld scripts are turn-level at
  10–100× wider ε. One label, two units, set by storage. Finding 009 has an addendum; nothing
  is inferred about their results.
- **DEFENSE** updated with E6 (preregistration exceptions, drift model not validated,
  sampler–trainer mismatch).
- **Paper**: no overfull boxes; artifact list includes E6.
- **transformers_ga rerun (closes R10's open item).** After the `datasets` guard, both sides
  reproduce the committed results exactly, except for wall-clock seconds. Detections: pre
  A2 40/60, A3 42/60, A3on 48/60; post 0/60. Raw output and comparison are in
  `benchmark/results/rerun_2026-12-17/`.

## R20 (2026-12-17 23:53 – 2026-12-18 ~00:10 UTC): E4 result, and three corrections it forced
- **E4 finished** (chain exit 0 at 23:53:31). `analyze.py`, committed before the run,
  produced `E4_RESULTS.md`. The gate passes (max D 1.4e-6 and 1.6e-6, bound 1e-4).
- **Main result.** Turn rows are sub-noise at all 12 recompute points: D/N_mb 0.34–0.85,
  and 0.36 and 0.56 at the two in-band points. E6 on Qwen gave 0.34–0.92. Two models agree
  on the order of the effect.
- **Inside verl's own loss**, the correction gives D_c exactly 0 at all 32 points.
- **Coherence.** The preregistered rule says "coherent" in all 5 runs, so we report the
  flag. We also report why it is weak: the baseline cosine is negative in every run, the
  differences' own cosine is −0.02 to 0.28, and there are 3 pairs per run.
  - Exploratory T_c = 1 + (T* − 1)/c gives 15–26 steps at the in-band points.
  - That is a hypothesis for a training run, not a result.
- **Predictions.** P4 fails, as on E6 (both units clip at large drift). P7 fails (0/12).
  P5 holds for turn only.
- **Correction 1: the toy's clip-rate claim does not transfer.** The toy says turn rows clip
  ~1.4× more. On E4's arrays, verl's clip fraction is lower for turn rows at 10/12 recompute
  points.
  - What transfers is *which* tokens are clipped. Exploratory `clip_direction.py`:
    storage flips 9–29% of tokens, in both directions, at all 12 points.
  - OUTREACH Drafts 4 and 6 were rewritten. DEFENSE has a row for this objection.
- **Correction 2: weighting language.** Both protocols define the realism band as a
  *token-weighted* zeroed fraction under the episode unit. EXPERIMENTS, README, DEFENSE,
  NOVELTY, paper and site had said "X% of episodes".
  - All are now "of tokens (episode unit)". The numbers are unchanged; only the label was
    wrong.
  - The paper's E4 section now defines the band.
- **Correction 3: mismatch model.** Out of sample on E4: MAE 0.058 vs 0.071 trivial,
  Spearman 0.60, under-predicts in 19/28 conditions. THEORY §4 now says: modestly better than
  trivial on one model, tied on the other, not validated.
- **Propagated** to README, DEFENSE, NOVELTY, OUTREACH (drafts only), THEORY, paper and site
  (local only; nothing pushed or deployed).

## R21 (2026-12-18 ~04:40–06:05 UTC): E7 design, pilot gates, and two numerical findings
- **Question (reviewer's):** does the turn-vs-episode discrepancy shrink like sampling noise,
  or does a systematic part b persist? THEORY §10 (written before any E7 number):
  E‖Δ_B‖² = ‖b‖² + tr Σ_Δ/n; the systematic part equals sampling noise at n* = tr Σ_G/‖b‖²
  groups. b = 0 is not a plausible null (asymmetric clip, drift correlated with A), so the
  decisive quantity is n* against production batch sizes.
- **Prior art** checked first (NOVELTY rows 21–25): McCandlish et al.'s two-batch-size noise
  scale is the same estimator applied to G; Hilton–Cobbe–Schulman (PPO not batch-size
  invariant); 2602.03386 (surrogate bias accumulation); SORL (turn-level IS by design).
  Nothing found that measures a storage discrepancy against batch size.
- **Code:** collect.py (i.i.d. groups, independent pools), e7.py (per-group VJPs of episode
  credit and five unit differences; exact sums and Gram; CountSketch for cross terms),
  drift.py (θ₀ + λu, u an Adam step from a separate pool), analyze_e7.py (U-statistics,
  jackknife, disjoint-batch direct observation, cross-pool prediction, pooled runs). The
  synthetic test passes (coverage 6/6 per unit; 0/18 cross-pool failures).
- **Finding 1 (numerics; gate failed, kept).** The first θ₀ gate used old log-probs cached by
  another process and was not exact (group 0 D_c ~1e-6). fp32 CPU log-probs differ by up to
  ~1e-4 nats across processes or thread counts. With old log-probs recomputed in-process,
  per group, right before the current ones, group 0 is still not bitwise zero (D_c 3.9e-7,
  ‖Δ‖²/‖G‖² ≈ 1e-13; a discarded warm-up forward did not change it). Group 1 is exactly zero
  only because it is a zero-advantage group. **"Exact" therefore means exact in real
  arithmetic and at the fp32 noise floor here, not bitwise.** The drift at the mid level is
  4 orders of magnitude larger (token δ std 3.8e-3).
- **Finding 2 (the correction is exact in real arithmetic, not bitwise in fp32).** Its credit
  sums rows and then episodes; the episode unit sums tokens directly. At nonzero δ the two
  credits differ by summation order (3.6e-7 relative in the gate). The E7 gate and the E8
  assertion were changed from "bitwise equal" to "relative difference ≤ 1e-5" before any
  confirmatory result.
- **Memory.** Unbatched per-group pass peaks at 13.3 GB of 14.3; the batched VJP was
  OOM-killed. Nothing runs alongside a gradient pass.
- **Calibration (pilot, 128 groups; episode-unit clip over all tokens):** λ 5e-8 → 0.003,
  1e-7 → 0.029, 1.5e-7 → 0.086, 2e-7 → 0.136, 3e-7 → 0.199, 5e-7 → 0.276, 7e-7 → 0.301,
  1e-6 → 0.33, 2e-6 → 0.36 (saturating). At low drift the turn unit clips far more than the
  episode unit (0.025 vs 0.003 at 5e-8; 0.124 vs 0.029 at 1e-7); near the band they converge
  (0.25 vs 0.20 at 3e-7). Levels: low 1.5e-7, mid 3e-7, high 5e-7.
- **verl episode-id producer** added to the local patch (V1 trajectory keys → episode_index,
  episode_num_rows, written by `_compute_advantage`); test 6 passed. Remaining limitation:
  worker fetch not traced; mini-batch and micro-batch splits can separate an episode's rows
  (the option then raises).

## R22 (2026-12-18 06:10 – 2026-12-19 01:00 UTC): a wrong conversion caught, the pilot, preregistration
- **Error found in our own prediction (corrected before any confirmatory result).** THEORY
  §10.4 had translated E4's exploratory "15–26 steps" into n* ≈ 120–210 groups. E4's T_c
  compares the *whole* accumulated difference (systematic part plus its own fluctuation)
  with accumulated noise, so T_c = (tr Σ_G − tr Σ_Δ)/(n‖b‖²) = (n* − n_×)/n, not n*/n. Found
  when the E8 synthetic test crossed at 6 steps while T* was 16. Fixed in THEORY, analyze_e7
  (T_c(8) with CI) and analyze_e8 (T_cross = 1 + (V − m)/U); commit a299bb1, 06:30.
- **Pilot (exploratory, 128 groups, mid λ, clip 0.199; commit 8c7000d).** Turn unit:
  θ = 1/n* = 0.0157 ± 0.0030 (z 5.2), n* = 64 groups [46, 102]. The disjoint-batch
  cross-product ⟨Δ_B, Δ_B'⟩ stays at 1.2–1.4 from n = 1 to 64 while the noise term falls from
  84 to 1.0 — what a persistent systematic part predicts. perm (same segment lengths, random
  boundaries) ≈ turn (‖b_turn − b_perm‖²/‖b_turn‖² = 0.09 ± 0.03). T_c(8) = 6.6 [4.6, 11.3],
  outside E4's 15–26. Not confirmatory: this pool also set the sizing.
- **Numerics finding 3.** torch's fp32 `.norm()` over a 124M-element vector is off by ~1.5% on
  this CPU (1.0987 vs 1.1156 in fp64 on a random vector; fp32 `dot` is within 2e-4). E8's
  per-iteration norms were fp32; the smoke test exposed it (accumulated vs per-step norm after
  one step: 0.8783 vs 0.8724). Fixed to fp64. E4/E6 were already fp64 (E4 deviation log); E7's
  Gram is fp64.
- **Memory.** analyze_e7 held six 124M sums in fp64 (10.9 GB at 128 groups; pooled 2 × 256
  would not fit). It now memory-maps and streams (4.0 GB; results unchanged to 3e-9).
- **E8 smoke tests.** Recon arm: credit rel. diff 6.3e-8, verl statistic max |diff| 5.3e-11.
  Episode arm at full size: minibatch-1 clip 0.106 / 0.184, 236 s per iteration, 11.5 GB.
- **Infrastructure.** The container restarted at ~00:37 on 2026-12-19 and killed the chain
  during confA rollouts (394 of 2048 episodes kept; no gradients existed). Resume made
  restart-safe (atomic checkpoints, roll back to the last checkpoint, half-written lines
  dropped; test_resume.py). The session's disk allowance was nearly full: 16.7 GB of
  redundant ignored binaries deleted (the pilot reproduces exactly from its stats.npz); E6
  checkpoints (30 GB) left untouched.
- **Preregistration committed (b1c4f76)** before any confirmatory gradient: E7 N = 256 per pool,
  E8 32/3/16 iterations at lr 3e-7. `reproduce.py` added (mechanism, 127 correction tests,
  every analysis recomputed from committed compact statistics).

## R23 (2026-12-19 01:35 – 18:40 UTC): E7 primary result; E4's horizon withdrawn; a second restart
- **E7 primary, confirmatory (mid drift, confA + confB, 256 groups each; commit f71991e).**
  Verdicts applied by `evaluate_protocol.py` (committed d8f621b before any confirmatory
  analysis). All gates pass: correction credit rel. diff ≤ 1.39e-6 in every group (gate 2,
  limit 1e-5), sketch ≤ 0.024, jackknife max share 0.12, sign-flip null 0.015–0.03.
  Episode-unit clip fraction 0.207 / 0.186 (in band).
  - H1 **confirmed**: turn z = 7.4 (confA), 6.9 (confB).
  - H2 **within production batch sizes**: pooled n* = 59.4 [49.8, 73.6] groups of 8 (≈ 475
    episodes); per pool 54.6 [43.2, 74.2] and 65.2 [50.7, 91.3].
  - H3 **validated**: each pool's estimates predict the other pool's disjoint-batch curves;
    1/21 checks fail (a noise check at n = 32) and 0/21.
  - H4 **fails**: T_c(8) = 6.0 [4.95, 7.67] steps, not E4's 15–26. E4's exploratory horizon
    is withdrawn; under the fixed-θ model the crossing comes ~3× sooner. Whether it holds
    along a trajectory is E8's question.
  - H5 **explained by segment lengths**: ‖b_turn − b_perm‖²/‖b_turn‖² = 0.071 [0.042, 0.101].
    b_perm (same segment lengths, random boundaries) is close to b_turn: their difference has
    7% of b_turn's squared norm. Random cuts and 16-token blocks give n* ≈ 80–85. Where the
    cuts fall barely matters; that there are cuts, and how long the segments are, does.
  - H6: κ = 0.32 [0.25, 0.39], cos(b, μ) = 0.67, β² = 0.23. Turn rows step about 32% further
    along μ (κ); that component is cos² = 45% of ‖b‖², the other 55% changes direction.
    [Wording corrected 19 Dec: an earlier version said "about a third of the effect", which
    misread κ as a share of b.] Exploratory (not preregistered):
    the orthogonal part alone equals the noise at n*_⊥ = 108 [87, 144] groups.
  - Direct observation (pooled, disjoint batches): ⟨Δ_B, Δ_B'⟩ stays at 1.1–1.3 from n = 2 to
    256 while the noise term falls from 36.8 to 0.19; ρ²_obs = 1.35 at n = 64, 2.58 at 128.
  - Scope unchanged: GPT-2 124M, one toy task, fixed θ, one drift direction. Not a training
    outcome.
- **Second container restart.** The chain died at ~05:12 UTC, 3 of 32 iterations into the E8
  episode arm, and was found at 18:30 (uptime from 18:26). Likely cause: no turn and no
  background task was active, so the idle container was reclaimed. E8 episode arm restarted
  from iteration 0 per its protocol (deviation logged, 8488a6c); the chain's re-run of the
  E7 analyses reproduced the committed files byte for byte. A background watcher now stays
  armed while the chain runs.
- **Prior art recheck:** ATPO (arXiv 2601.04767) added next to SORL: a deliberate turn-level
  objective, no batch-size measurement.

## R24 (2026-12-19 18:40 – 22:30 UTC): E8 online result; a κ misreading corrected
- **Site** now shows E7. Its numbers are parsed from PROTOCOL_VERDICTS.json and the text
  refuses to render unless H1 is confirmed and H3 validated (bfb5ee1).
- **Correction (κ).** NOTE, README, log, paper and site said "about a third of b is a step-size
  change". κ = ⟨b, μ⟩/‖μ‖² = 0.32 is b's component along μ in units of μ: turn rows step about
  32% further along μ. That component is cos² = 45% of ‖b‖²; the other 55% changes the
  direction. Fixed everywhere (bfb5ee1).
- **E8 ran to completion:**
  - episode arm: 32 iterations, 18:35–20:32
  - recon arm: 3 iterations, 20:32–20:46
  - turn arm: 16 iterations, 20:46–21:51
  - All exited 0. The chain's preregistered analyses also exited 0. Results:
    `experiments/e8_online/RESULTS.md` (0fdaaaf).
  - **E8-H1 confirmed, marginally:** U_Δ = 0.163 ± 0.097, z 1.68 against 1.645. The interval is
    approximate (lag-1 correlation 0.80 ± 0.14). Control passes.
  - **E8-H2:** T_cross = 53.5 [23.8, ∞) overlaps 15–26, so it is consistent, but not promoted:
    E7's H4 failed. 15–26 stays withdrawn.
  - **E8-H3:** per step, the discrepancy and the noise are as large as at fixed θ (‖Δ‖² 2.72 vs
    2.98; V 11.3 vs 9.2). Across steps, alignment is about 1/8 of ‖b‖² (0.16 vs 1.24). T\* = 69
    [31, ∞) steps vs E7's 7.4 [6.2, 9.2]; the intervals do not overlap. Design difference, not
    isolated: E7 has one drift for all groups, while E8 has a fresh minibatch-0 Adam step every
    iteration.
  - **Turn arm:** z −0.10 over 16 iterations. Exploratory (exploratory_prefix.py): the episode
    arm's first 16 iterations give z 1.40, so the arms are indistinguishable at equal length.
  - **Recon:**
    - Credit ≤ 7.0e-7 and verl statistic 1.0e-10: pass.
    - Rollouts are identical at iteration 0 and diverge after a rounding-level parameter
      difference, so criterion 3 does not apply from iteration 1.
    - The 1e-5 norm-relative parameter threshold was too loose to be informative (the
      difference is 0.39 of the distance moved). Recorded as a weakness of the protocol.
  - **What changes:** the headline is now that n\* = 59 is a per-update statement. Over online
    steps in this run, what accumulates is about 1/8 as large. The note, README, paper, DEFENSE,
    EXPERIMENTS and THEORY are updated.
  - **Still to do:** the parameter distance between the turn and episode arms (protocol-listed;
    needs two 650 MB states, to be computed after the E7 secondary runs release memory); E8-H3
    against E7's low and high drift.
- **reproduce.py** compared only finite committed values. The turn arm's T\* = ∞ would have
  passed against any recomputation. Fixed: non-finite values must match (1f48517).

## R25 (2026-12-21 UTC): code review of PR #1 and the fixes it caused
A reviewer subagent read the branch against main (verdict "with fixes"). No new experiment was
run. What it found, and what changed:
- **Overstated summary of E8.** "About 1/8 as aligned from one step to the next" was wrong:
  consecutive steps keep 0.80 ± 0.14 (0.65 of E7's ‖b‖²); the 1/8 is the all-pairs mean over a
  32-step window, which depends on the window. "Adds up about 9× more slowly" is the point
  estimate; the 95% lower limit gives at least about 4×. README, NOTE, RESULTS, paper, DEFENSE
  and site now say: it decorrelates as the policy moves; T\* = 69 [31, ∞), ≥ ~4× E7's 7.4; in the
  one observed trajectory the accumulated discrepancy exceeded the accumulated noise from
  iteration 15 to 29 (ratio 1.02–1.62; 0.98, 1.03, 0.69 at 30–32). That curve includes the
  per-step variance and is one path, so it does not test T\*.
- **Stale "no training run on a real model".** E8 is a real-model training run (GPT-2, toy game,
  16–32 iterations). Narrowed everywhere to "no training-outcome result on a real model".
- **"E4's 15–26 lies inside the online interval."** It overlaps T_cross's [23.8, ∞) only at its
  upper end. Fixed in the paper, EXPERIMENTS and site.
- **κ wording.** "Turn rows step 32% further" ignores Adam; it is the turn-row gradient's
  component along μ that is about 32% larger.
- **Clip direction.** The "turn rows clip fewer tokens" statement holds at E4's mostly
  over-drifted points; at the realistic clip rates of E7 and E8 turn rows clip more (0.26 vs 0.20;
  0.19 vs 0.13). Paper E4 section, DEFENSE and site now say so.
- **Generators could leak local, unreported runs.** `paper/make_e7_tables.py` and `reproduce.py`
  now read only analysis files that git tracks (outside git, files that exist). `reproduce.py`
  also re-runs the preregistered evaluator on a copy of the committed runs, compares its JSON with
  `PROTOCOL_VERDICTS.json`, regenerates the paper's E7 tables and compares them, and reports
  skipped tests as SKIPPED instead of ok. `evaluate_protocol.py` is unchanged (preregistered), so
  its "Not run (yet)" line means "not in the committed runs".
- **Secondary-run status, stated one way everywhere:** confA_high completed after the draft and
  is not reported; confA_low was interrupted; confC was not started. The parameter distance
  between the turn and episode arms was not computed and is not reported.
- **Paper:** contributions and reproducibility now list E7, E8, NOTE.md and reproduce.py.
- `exploratory_prefix.py` gained a `--write` mode that regenerates its committed JSON (numbers
  unchanged).
- **Second review pass (fix commits only; verdict "with fixes", every new number checked
  correct).** Further changes:
  - "Turn rows clip more at realistic clip rates on GPT-2" overreached: E4's two in-band points
    go one way each (turn vs episode 0.31 vs 0.23 and 0.26 vs 0.28). Now limited to E7 and E8,
    with E4's split stated (DEFENSE, paper E4 section).
  - OUTREACH.md still said accumulation was unmeasured and that turn rows clip fewer on GPT-2;
    its drafts now state E7/E8 and the clip direction as above.
  - "Decorrelates as the policy moves" implied an untested cause, and the lag profile is not
    monotone (lag 8: 0.40 ± 0.19): now "decorrelates across steps". "Consecutive steps keep
    0.80" now says it is an inner product. The observed step-15–29 crossing carries "one noisy
    path, not a test" wherever it appears; it is out of the README's three-sentence summary.
  - E8 ran 3–32 iterations per arm (recon 3), not 16–32.
  - Deviation logs (E7 and E8 protocols): the completed confA_high is not reported in this
    release and is to be reported whatever its result; confA_low interrupted; confC_mid not
    started; E8-H3 compares with E7's mid drift only.
  - `reproduce.py` now compares every field of each committed analysis (including the
    cross-pool prediction, the lag profile, the accumulation curve and the E7 reference) and the
    exploratory prefix JSON, all at relative difference 0. The recon arm's three parameter-state
    fields need the uncommitted states and are reported as not recomputable. Both generators use
    the committed tree (HEAD), not the index, and run without a git binary.
