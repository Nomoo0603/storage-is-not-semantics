# Defense: the strongest objections, answered honestly

For each reader below: the objection they would raise first, our answer, and the
evidence. Where the honest answer is "you are right", it says so. **Status markers:**
✅ answered with evidence; ⚠️ partly answered; ❌ not answered (open).

Last revised after adversarial review 1 (`reviews/ADVERSARIAL_REVIEW_1.md`), E6 and E4. E4 and
E6 entries are filled only from committed replay outputs.

---

## 1. A skeptical Anthropic research engineer
*Cares about: is it correct, is it reproducible, is the claim no bigger than the evidence.*

| objection | answer | status |
|---|---|---|
| "Equal losses, different gradients: did you check gradients or just losses?" | Every comparison is on exact per-token credit ∂L/∂log π (autograd, float64 where stated) or on parameter gradients. Lemma 1 says when credit equality implies gradient equality. E4 measures both separately rather than assuming it | ✅ |
| "Your theory is trivial." | Mostly yes, and we now say so. Prop. 2 is a tautology. Remark 4(a) is 0·w = 0. The parts we think are useful are the classification by *fix* and the cross-row statistic with its no-loss-change shift form. Neither is deep | ✅ (conceded) |
| "Your first draft overclaimed." | Yes. An adversarial review found a false proposition (old Prop. 2), an overstated impossibility (old Prop. 4), two E3 claims contradicted by our own data, and a circular "model fit". All are withdrawn or corrected, and the withdrawals are listed in RESEARCH_LOG R13. The review is in the repo unedited | ✅ |
| "Can I reproduce it?" | Pinned framework commits (`frameworks.lock`). Every number comes from a committed script with raw output. `minimal_repro.py` runs in under 1 s. The correction's 127 tests run in about 20 s on CPU. `reproduce.py` runs both and recomputes every E7/E8 analysis from committed compact statistics in about a minute | ✅ |
| "Were protocols written before results?" | E3, E3b, E4 and E6 protocols were committed before their confirmatory runs. Amendments carry timestamps and say what had been seen (E3b amendment 1: progress counter only; E4 amendment 1: no result existed). E6's gate bound was raised from 1e-5 to 1e-3 before any replay output existed, because a real-model check showed an fp32 floor at 2.6e-5. The measured value (1.47e-5) would have failed the original bound, and we say so. E6's in-band arm (amendment 3) was added after the preregistered results were read and is labelled exploratory. One interim E4 progress line was seen by accident while checking a rebooted container; this is disclosed in E4's protocol | ✅ (with the disclosed exceptions) |

## 2. An OpenAI post-training researcher
*Cares about: does this change what I would do in a real run.*

| objection | answer | status |
|---|---|---|
| "Does it change training outcomes on a real model?" | **Not shown.** The only training-outcome evidence is a tabular toy in which clipping never helps. There, the final-reward gap vanishes with tuning, and a −0.4% AUC slowdown remains. E4 (GPT-2) and E6 (Qwen2.5-0.5B-Instruct) are fixed-data gradient replays, not training. E8's online GPT-2 runs (3–32 iterations per arm on a toy game) measure how the gradient discrepancy accumulates and make no outcome claim | ❌ |
| "On a real model, is the per-step gradient change big or small?" | E6, preregistered, Qwen2.5-0.5B-Instruct, one batch of 128 sampled episodes. Storing turns as rows changes the minibatch gradient by 53–63% of minibatch sampling noise at the decision point (k = 3), and by 34–92% across all nine points, while token drift varies ~170×. That is *sub-noise* by the rule fixed in advance: neither material nor negligible. No consistent behavioural direction. Caveat: every preregistered point zeroes 42–79% of tokens under the episode unit, far more than production GSPO. Only one exploratory point is at a realistic clip rate (64%). One rollout batch, a fresh Adam state, and dot products only: accumulation over a run is not measured E4, preregistered, GPT-2 124M, two datasets of 256 sampled episodes: 34–85% of minibatch noise at all 12 points, sub-noise everywhere, including 36% and 56% at the only two points with a realistic clip rate. Two models, one game family, the same order of effect | ⚠️ (real models, one batch each) |
| "Sub-noise per step can still add up over a run. Does it?" | Measured once online (E8, below). E4's preregistered coherence rule calls the per-step differences "coherent" across minibatches in all 5 runs, so we report the flag. The rule is weak: the baseline cosine between minibatch gradients is negative in every run (−0.07 to −0.17), which inflates the excess; the differences' own mean pairwise cosine is only −0.02 to 0.28, from 3 pairs per run. Exploratory, after the results were read: under the measured alignment, accumulated difference would match accumulated noise after about 15–26 steps at the in-band points. **E7 tested that horizon and it fails** (preregistered H4: T_c(8) = 6.0 [5.0, 7.7] steps at fixed θ), so the 15–26 figure is withdrawn. E7 does show a systematic part that does not average out (n\* = 59 [50, 74] groups). **Measured online (E8, preregistered):** in the episode arm the discrepancies' alignment across steps is U_Δ = 0.163 ± 0.097 (z 1.68 > 1.645: persists, marginally; approximate interval). It decorrelates across steps: the inner product of consecutive steps' discrepancies is 0.80 ± 0.14 (0.65 of E7's ‖b‖² = 1.24), of steps 16 apart −0.10 ± 0.14. The expected horizon at which the summed systematic part reaches the summed noise is T\* = 69 steps [31, ∞), at least about 4× E7's 7.4 at the lower limit; in the one observed trajectory the summed discrepancy exceeded the summed noise from step 15 to 29 (one noisy path, not a test). The turn arm shows no persistent part over 16 iterations (z −0.10), and over the same horizon the episode arm's z is 1.40 (exploratory) | ⚠️ (it adds up online, but slowly and only marginally significantly; one short trajectory per arm; [results](experiments/e8_online/RESULTS.md)) |
| "Your toy says turn rows clip ~1.4× more. Does that hold on a real model?" | Not in a fixed direction. In E7 (fixed θ) and E8 (online), both at realistic clip rates, turn rows clip more: 0.26 vs 0.20 and 0.19 vs 0.13 of tokens. E4's two in-band points go one way each (turn vs episode 0.31 vs 0.23 and 0.26 vs 0.28). On E4's arrays, mostly above a realistic clip rate, verl's own GSPO function clips a *smaller* fraction with turn rows than with episode rows at 10 of 12 recompute points (ratio 0.67–1.31) and at 15 of 16 rollout-mode points. What transfers is *which* tokens are clipped, not *how many*: storage flips the clip decision on 9–29% of tokens, in both directions at every recompute point (1–13% clipped only with turn rows, 6–23% only with episode rows; exploratory, `experiments/e4_gpt2_replay/results/clip_direction.txt`). Outreach and the paper now say this | ✅ (toy claim narrowed) |
| "GSPO's ε is tiny, so the clip is noise-driven anyway. So what?" | That is the mechanism we propose. At ε ≈ 4e-4, which tokens get zeroed depends on noise, and storage changes which tokens those are. Whether that matters for *outcomes* is exactly what is not shown | ⚠️ |
| "Is any published result affected?" | Possibly one. ARLArena (arXiv 2602.21534) reports GSPO's "sequence-level clipping" as the stable choice. Its public code (commit a25a2a22) stores each environment step of its WebShop and ALFWorld GSPO runs as its own row, and its vendored verl takes the ratio per row. So in that code the ratio is turn-level (finding 009, read from code, not run). Their math/TIR pipeline stores one row per episode, so there it is episode-level: one label, two units, set by storage. Not known: whether that commit produced the reported runs, and whether the unit would change their ranking. The authors have not been asked | ⚠️ (code-level observation; effect on their result unknown) |
| "Why not just use token-level PPO/GRPO?" | That is a valid answer for practitioners: token ratios are storage-invariant under token-mean aggregation (§2). The issue is only for teams that chose GSPO for its sequence-level stability and then store episodes as several rows | ✅ |
| "Matched clip rate: is the unit effect just ε?" | In the toy, mostly. Matching the clip rate closes about 88% of the fixed-ε gap; a reliable residual remains because *which* tokens are clipped differs. Papers that compare ratio units at a fixed ε (HISPO, GSsPO, CM-GSPO) should also compare at a matched clip rate | ⚠️ (toy only) |

**The decisive experiment (not run; needs GPUs and approval).**
- **Model:** a ≥1B instruct model.
- **Setup:** verl with bf16 FSDP + vLLM, on a multi-turn agent task.
- **Arms:** row-unit GSPO, episode-unit GSPO (this patch), and token-level GRPO.
- **Tuning:** equal-budget ε/lr per arm, ≥3 seeds.
- **Reports:**
  - success;
  - KL and entropy stability;
  - the logged clip-mismatch fraction between row and episode units.

A cheaper partial substitute: compute D_c and mismatch fractions from logged
(ℓ, ℓ_old, ℓ_rollout) of an existing production GSPO multi-turn run. That needs no
gradients and no training.

## 3. A Google DeepMind RL scientist
*Cares about: is the conceptual framing right, and what is the general principle.*

| objection | answer | status |
|---|---|---|
| "Isn't this just 'the clip unit changes the update', known from factored action spaces?" | Yes, the same mathematics (arXiv 2301.10919, NOVELTY #13). What is specific here is that the unit is set by *storage*, silently, rather than by declaration. The fix therefore has to cross a framework boundary: rows, micro-batches, DP ranks | ✅ |
| "Your toy has no reason to need a trust region." | Correct, and now tested. E3b's preregistered stage 1 added PPO epochs (4, 8) and reward noise (p = 0.05, 0.3) to make clipping useful. In all three regimes the best clipped config beat the best unclipped one by at most 0.0010 in final reward, against a criterion of 0.02. E3b stopped there: we could not build a toy that needs a trust region, so the toy says nothing about the regime that matters | ❌ for the toy; the answer has to come from a real model |
| "The drift model assumes exchangeability." | Yes. On E6's real drift, within-turn correlation is essentially zero (ICC ≤ 0.02), so exchangeability is not badly wrong there. But the out-of-sample check (exploratory) gives MAE 0.053, against 0.054 for a trivial predictor: the model fits no better than copying the other half's value. It is not validated. E6 also shows mismatch is not monotone in drift; our preregistered prediction of monotonicity failed 0 of 4 | ⚠️ (not validated) |
| "What is the general principle?" | A loss whose clip decision depends on an aggregate over a *storage unit* turns the storage layout into a hyperparameter, unless the aggregate is defined on the semantic unit. The fix is to make the aggregate a declared, all-reduced statistic | ✅ |

## 4. A framework maintainer (verl / slime / SkyRL)
*Cares about: is the patch correct, safe and small, and does it break anything.*

| objection | answer | status |
|---|---|---|
| "Default behaviour?" | Bitwise unchanged: hex floats of the loss and every gradient entry, for token-mean and seq-mean-token-mean | ✅ |
| "Does it silently do the wrong thing in modes it does not support?" | No. It raises for `seq-mean-*` aggregation, `rollout_is_weights`, rows split across micro-batches, missing fields, and a process group without `num_episodes`. Under DP, a row-count channel detects missing rows | ✅ |
| "Can I turn it on today?" | **No.** Nothing in verl produces `episode_index` / `episode_num_rows`. Micro-batch packing does not co-locate an episode's rows, and dynamic batch sizing breaks co-location. The extra-forward mode is not wired. These are stated in `correction/README.md` | ❌ |
| "Is there a smaller change?" | Yes: the old-log-prob shift (Remark 4b) needs no loss-code change. It still needs the episode statistic at the current θ, and everything else that reads `old_log_probs` must see the unshifted values | ✅ |
| "Your tests only cover float64 and the easy case." | That was true before the review. There are now 20 float32 random cases, 8 float32 cases with the trainer's global token-count normalisation, and a coverage assertion (19/40 random cases have a row/episode clip mismatch). There is also a 2-rank gloo test of the missing-row check | ✅ |
| "Is this a bug in my framework?" | Only if your declared objective is episode-level GSPO and you store episodes as several rows. Declared segment-level ratios are a different, valid algorithm. We would file nothing without that evidence of the intended contract | ✅ |

## 5. A systems reviewer
*Cares about: cost, numerics, distributed correctness.*

| objection | answer | status |
|---|---|---|
| "Cost?" | Co-location costs nothing. One extra no-grad forward costs about +⅓ of a forward-backward, about +¼ with activation checkpointing, and nothing at the first minibatch. The all-reduce is O(#episodes) floats | ✅ (analysis; not benchmarked on GPU) |
| "At GSPO's ε, isn't sampler–trainer mismatch bigger than any storage effect?" | Possibly, and E6 shows how large it can be. With the bf16 sampler's log-probs as old values (bypass mode), the mismatch alone zeroes 60% of tokens (episode unit) at ε = 3e-4/4e-4, before any update. That is an HF bf16 sampler on CPU against an fp32 trainer, so the number is setup-specific. The phenomenon is known (verl #2953, VeXact) | ⚠️ (one setup) |
| "Is the statistic exact in bf16?" | Only if the no-grad forward is numerically identical to the training forward. At GSPO's ε, bf16 noise in m_τ can flip clip decisions. Co-location avoids this, because it uses the same forward | ⚠️ |
| "Deadlocks under DP?" | The collective must be called in lockstep. With dynamic batch sizing, ranks can differ in micro-batch count, and the call would hang. Documented, not solved | ⚠️ |
| "Your E4 'on-policy' bf16 mode: is it realistic?" | No. GPT-2's logits reach ±150–310, so the fp32-trainer vs bf16-sampler gap is far larger than in a modern bf16-vs-bf16 pipeline. E4 labels those numbers and draws no practice conclusions from them | ✅ (conceded) |

---

## Acceptance: does this meet the bar?
**As a research result for a frontier post-training team: not yet.** What exists is a
careful, honest engineering note:
- a correct classification;
- a small exact fix with a tested patch;
- a toy that rules out the naive "storage harms learning" story at fixed
  hyperparameters, but cannot speak to the regime that matters;
- two real-model gradient replays that measure the per-step storage effect against
  minibatch noise: E6 on Qwen2.5-0.5B-Instruct and E4 on GPT-2. Both are done and agree: of
  the order of the noise (34–92%), never above it, at every tested point. Most points lie
  outside the realistic clip regime. Only three points are in band: two preregistered E4
  points (36% and 56%) and one exploratory E6 point (64%, added after the preregistered
  results were read). E4's coherence rule says the difference could accumulate; no run
  measured that. All of this is fixed-data replay of three steps, not online training.

**Per reader** (counts from the status markers above, after E4):

| reader | answered / partly / open | verdict |
|---|---|---|
| 1. Skeptical research engineer | 5 / 0 / 0 | Would accept it as a correct, reproducible engineering note whose claims are no bigger than its evidence. It would not be called a research result |
| 2. Post-training researcher | 2 / 4 / 2 | **Not met.** The question this reader cares about, whether outcomes change, is open. So is whether the per-step difference accumulates |
| 3. RL scientist | 2 / 1 / 1 | **Not met.** The framing holds and is mostly known. The toy cannot reach the regime where the trust region matters |
| 4. Framework maintainer | 5 / 0 / 1 | Would review the patch as safe and default-preserving. It cannot be turned on end to end, because nothing produces episode ids. That makes it an issue or design discussion, not a mergeable PR |
| 5. Systems reviewer | 2 / 3 / 0 | Partly met. The cost and the collectives are accounted for. bf16 exactness and sampler–trainer mismatch are measured only on CPU-HF setups |

So the standard set for this project, acceptance by all five, is **not met**. Three of five
would accept parts of it, and none would accept it as a frontier result. This is said
plainly, not softened.

**What would change the verdict:** the decisive experiment in §2, or its log-only
substitute, run on a modern model. Either a reproducible outcome difference or a clean
null in the regime where clipping matters would be publishable.

**What is publishable now, at its true size:**
- the framework patch with its tests, as an upstream PR (not opened);
- a short technical note: the classification, the fix, the toy calibration and the E4/E6
  measurements;
- the recommendation to run move-the-cut off-policy against the declared unit.
