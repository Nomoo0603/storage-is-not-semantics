# Novelty ledger: what is known, what is open, what would be new

Searched 2026-12-15 to 2026-12-17:
- GitHub REST search (issues/PRs) of verl, slime, SkyRL, TRL, OpenRLHF, NeMo RL, prime-rl;
- web search (arXiv listings, project pages);
- the polgrad 0.2.1 source from PyPI;
- framework source at pinned commits (`frameworks.lock`).

**Limits of the search:**
- Until 2026-12-17 ~17:05 UTC, arxiv.org and huggingface.co were blocked from this machine,
  and papers were read from abstracts and mirrors.
- After the hosts were allowed, the full text (arXiv HTML, plus the PDF for GSPO's
  Figure 2) was read for rows 1, 4, 7, 8, 17 and 18–19. Every quoted number in those rows
  was checked against it on that date.
- Other rows are as before. In particular, rows 10–13 were checked by title and author
  through the arXiv API only.
- Inline PR review comments are not covered by issue search. That gap is how we missed
  the CodeRabbit comment for finding 008.
- A search that finds nothing is reported as "not found", never as "novel".

## Ledger
| # | Exact existing result | Evidence / primary source | Overlap with this project | Unresolved question | What would be new |
|---|---|---|---|---|---|
| 1 | GSPO: length-normalised sequence ratio s_i = exp(mean log-ratio), clipped at (3e-4, 4e-4). GSPO-token variant with sg[s_i]·π/sg[π] | Zheng et al., arXiv 2507.18071v2. Full text checked: ε = 3e-4 / 4e-4 (GRPO baseline 0.2 / 0.27). §5.2 and Fig. 2: average clipped-token fraction 0.15 for GSPO vs 0.0013 for GRPO (Qwen3-30B-A3B-Base cold-start), "two orders of magnitude" | Defines the objective whose unit we vary | What "the sequence" is when an agent episode spans several stored rows | n/a (definition) |
| 2 | "GSPO ... will operate over one turn [under step-wise training]; while in normal training it operates over the entire trajectory". Also flags non-token off-policy correction, sequence_mean, seq_mean_token_sum_norm and use_kl_in_reward. Cites a "Chunked MDP" post arguing turn-as-sequence may help | SkyRL issue #1278 (skyrl-project/SkyRL, open, 2026-03-05) | **The qualitative core observation is known**, and nobody should claim it as new | Magnitude; whether it survives tuning; whether it is fixable; which operations are affected and why | Measurement (E3, E4), classification by fix (THEORY §2), exact correction and its shift form (§5–6) |
| 3 | "Segment count becomes an implicit, unintended optimisation weight". Per-row `loss_weight` (1/N or T_j/mean T, renormalised) on every term. "Under token-mean ... splitting is already partition-preserving". Explicitly "not a channel for importance ratios". Production GUI-agent GRPO/GSPO data (~250k rows): solve-rate gap +10.5 to +13.8 pp; cos(adv_w, adv_u) 0.73–0.75; live 20-step A/B 0/3 predictions confirmed | verl PR #7580 (open, 2026-08-27) | **The linear (weight) dependence is known, fixed in a PR and measured at scale** | The ratio/clip dependence (type iii), which the PR leaves out of scope by design | The remark that multiplicative weights cannot undo a clip (THEORY Remark 4). Trivial, and consistent with the PR's own stated scope; not a contribution on its own |
| 4 | Outcome–mass alignment: outcome-statistics multiplicity and objective-mass imbalance in step-wise agent training. Leaves IS ratios and clipping unchanged. +7.0–9.4 pp ALFWorld; WebShop nAUC 0.399 → 0.511 | arXiv 2611.16816 (full text). States that it changes "neither ... importance-ratio, and clipping mechanisms". Evaluated with GRPO, plus GiGPO and GSPO adapters. The nAUC 0.399 → 0.511 is on WebShop-SOL; ordinary WebShop gives mixed effects | Linear dependence, with **training impact shown** | Ratio-unit effect | Same as #3 |
| 5 | Reward KL summed across linear GRPO session segments. A "move the cut" test changes a 987,508-parameter chess LM's gradient by **0.926%** relative L2 (16 games, 32 rows, 342 tokens, β = 0.001); 0% with `grpo_sum_segment_kl` | verl PR #8984 (open, 2026-12-03); repro in #1147 comment 7364667719 | The **move-the-cut gradient test is the same method** as our R15–R18. A real-model, real-framework measurement for a linear dependence | GSPO ratio unit; on-policy invisibility; scaling with drift | E6 and E4 numbers for the nonlinear part (relative to minibatch noise, not as a bare %); the drift-heterogeneity model (THEORY §4) |
| 6 | Minibatch-invariance and rejected-token isolation tests over all verl policy losses (26 pass, 9 strict xfail). One xfail: gspo/geo_mean "rejected tokens pollute the sequence ratio" (#8636) | verl PR #8637 (open, 2026-11-11) | Invariance testing inside the framework. The masking aspect of sequence aggregates | Partition invariance of sequence ratios is not among its tests | The partition relation, and the monoid correction, which handles masks |
| 7 | **Intentional** segment-level ratios, claimed beneficial. HISPO: entropy segments, segment geometric-mean clipped IS, Qwen3-1.7B-Base; Table 2 gives +2.50 AIME25 Acc@8 over the best baseline (GSPO 5.83 → 8.33), but its own fresh paired bootstrap (Table 7) gives AIME25 +2.92 [−0.42, +7.08] and macro Acc@8 +0.25 [−1.48, +2.01] vs GSPO. GSsPO / Workflow-R1: turn sub-sequence ratio. CM-GSPO (defined in Glasseek, adopted by Bathys): length-normalised per-sub-trajectory ratios on recorded contexts, plus advantage reweighting for the extra weight of split rollouts. Glasseek's 9B ablation, "+CM-GSPO" vs "+Compaction" (GSPO), gives BrowseComp 55.0 → 61.6 and GAIA-Text 65.0 → 75.7 (200-question subset, 3 runs). A²TGPO: turn-level ratio with IG-adaptive per-turn clip ranges. AgileRL `importance_sampling_level` | arXiv 2609.15471, 2602.01202, 2610.16998 / 2611.32660, 2605.06200 (full texts checked); AgileRL docs | Segment ratios as a design. **Not bugs** | Do the reported gains come from the unit or from an implicitly different effective clip? **None of the three ablations isolates the unit.** A²TGPO adds the turn ratio and the adaptive clip in one step. Glasseek changes the ratio unit and the reweighting together. HISPO changes segments, ratio and saliency weights together. None reports matched clip rates | E3 (toy): matching the clip rate closes ~88% of the fixed-ε gap; a reliable ~12% residual remains (*which* tokens are clipped differs). A suggested control for such papers: compare units at matched clip rates, and report the residual |
| 8 | Multi-segment / compaction training is deployed. CompactionRL: PPO with a token-level ratio and token-level loss ("token-level normalization removes this segment-count bias"), cross-segment GAE. Mosaic: GRPO with token-level ratios, session-aware advantages. NeMo RL compaction docs: one reward/advantage per logical rollout. RECAP, SuffiCE: compaction RL, ratio unit not checked | arXiv 2607.05378, 2610.22174 (full texts checked); 2611.31258, 2611.41420 (abstracts); NeMo RL docs | Shows the setting is real. **CompactionRL and Mosaic use token-level ratios, so the ratio-unit issue does not arise in them**; they address only the weighting | Systems that combine compaction or step-wise storage with *sequence-level* ratios: CM-GSPO (#7) by design, ARLArena (#18) by storage | The correction applies under compaction (THEORY §6–7) |
| 9 | polgrad 0.2.1: typed reference semantics; conformance of loss and ∂L/∂logπ against references on ragged fp64 batches; vendored verl/OpenRLHF; micro-batch aggregation; GSPO with one ratio per row. **No notion of a multi-row episode or partition** (source inspected: `registry.py`, `conformance/harness.py`, `aggregate.py`) | PyPI polgrad 0.2.1 (github.com/SaifPunjwani/polgrad) | Our A1 baseline is a polgrad-*inspired* reimplementation, not polgrad. The reference-conformance idea is theirs | Multi-row episodes | Partition relations. Real polgrad has now been run as a baseline (EXPERIMENTS.md T1): it catches 2/12 bugs, all 2 that are inside its documented scope |
| 10 | TrainCheck: infers training invariants from traces via relation templates. Caught 18/20 reproduced silent errors within one iteration; 6 new bugs in training libraries | Jiang et al., OSDI '25, arXiv 2506.14813 | Invariant-based silent-error detection for DL in general | RL-objective semantics (partition invariance of a declared objective) is not an inferred-trace invariant | Domain-specific objective relations. Whether TrainCheck would flag any of our bugs is **untested** |
| 11 | TTrace: compares a distributed candidate's intermediate tensors against a single-device reference; estimates round-off tolerance by perturbation; 11 existing + 3 new Megatron-LM silent bugs | Jiang et al., arXiv 2506.09280 | Differential testing against a reference, with a principled tolerance | Semantic choices that are numerically "correct" but violate the intended contract | Objective-level relations |
| 12 | µPRL: mutation testing for deep RL from a real-fault taxonomy (ICSE '25) | Thomas et al., arXiv 2408.15150 | Evaluating test adequacy against real faults | LLM post-training losses | Our real-bug benchmark, though n is small (LIMITATIONS.md) |
| 13 | Compound vs per-sub-action ratio clipping in factored action spaces changes the PPO update | arXiv 2301.10919 (joint action loss) | **The same mathematical phenomenon** (the clip unit changes the update) in another setting | Agent trajectories, storage-driven units | Transfer of the idea, plus the storage-driven framing |
| 14 | Finding 008's defect (verl V1 RS on final output zeroes the session's other outputs) identified by an automated reviewer before us | CodeRabbit review comment 4923190037 on verl PR #8754, 2026-12-15T02:05Z | Our finding 008 is a rediscovery | – | Only our GRPO gradient measurement |
| 15 | OpenRLHF global token-mean across gradient accumulation | OpenRLHF PR #1249 (c5bebd1, closed 2026-06-08) | It is the `later` fix of our held-out bug openrlhf-df78645 | – | – |
| 16 | Rollout-engine log-probs differ from the trainer's recompute, so "on-policy" training is silently off-policy; TIS patches | verl #2953; polgrad README | δ ≠ 0 even at the first minibatch (THEORY §3) | Its interaction with the ratio unit | E6 bypass mode: the bf16 sampler's log-probs alone zero 60% of tokens (episode unit) at GSPO's ε before any update (HF bf16 on CPU; the number is setup-specific); E4 `rollout` mode: about 48% of tokens on GPT-2, whose logits reach ±150–310, so not representative |
| 17 | Other IS-granularity designs: sequence-level clipping stabilises (ARLArena); prefix and cumulative ratios (CTPO, MinPRO); trajectory-aware correction (TAPO); KLip-PPO; EPIC | arXiv 2602.21534, 2605.07331, 2601.22718, 2610.13020, 2606.23932, 2610.29999, 2608.01418 (PNPO: prefix geometric-mean ratios; "does not consistently outperform GSPO with one epoch") | The design space we sit in | – | Not tested here (E3 limitation) |
| 18 | ARLArena, a "unified framework for stable agentic RL" built on verl. It "segment[s] each complete trajectory into multiple single-turn samples for policy optimization", and finds that "sequence-level clipping ensures stable improvement" (GSPO) while tolerant clipping (CISPO, SAPO) collapses. Qwen3-4B/8B, on ALFWorld, WebShop, Sokoban and TIR Math | arXiv 2602.21534v3 (full text checked: §4.1, training details) | Under its stated pipeline, each stored sample is one turn. Their public code (WillDreamer/ARL-Arena a25a2a22, vendored verl 0.5.0.dev) confirms this for the WebShop and ALFWorld GSPO scripts: one row per environment step, ratio per row (finding 009, read from code, not run). So **in that code, what is reported as "sequence-level" clipping is turn-level clipping.** The math/TIR pipeline, read since, stores one row per episode with tool outputs masked, so its ratio is episode-level: the same label covers two units, set by storage (finding 009 addendum). Not checked: that this commit produced the paper's runs. A published algorithm comparison in which storage determined the unit and the label did not | Would GSPO's advantage over the tolerant-clip methods hold, grow or shrink with episode-level ratios? | A matched-clip-rate, episode-vs-turn rerun of such a comparison. Not feasible on our CPU (DEFENSE §2) |
| 19 | Training–inference mismatch "changes the effective optimization problem", and small token-level numerical disagreements can independently cause collapse. Isolated with a zero-mismatch reference (VeXact) | arXiv 2605.14220 (abstract) | **The same kind of claim from numerics**: infrastructure silently changes the optimisation problem. Ours is from storage | Interaction between mismatch and the ratio unit: E4 `rollout` mode | Storage-induced (not numerics-induced) changes, with an exact correction |
| 20 | Dr.GRPO (`seq-mean-token-sum-norm`) with `loss_scale_factor=None` normalised by the padded micro-batch width, "which can vary across splits". The fix normalises by the configured rollout response length, with a one-time warning on fallback | verl PR #9130, open and unapproved as of 2026-12-17. Opened 2026-12-08; last commit 1edc46a4, 2026-12-10. Code read via the PR ref; page read 2026-12-17. Its minimal case: lengths 2 and 8, global batch 2. Sample 0's gradient is −0.0625 as one micro-batch and −0.25 when split. **We ran it** (`experiments/verl9130_check`, verl's own `ppo_loss`). It is −0.0625 vs −0.25 at the merge base and at our pin 6e278ed7, and −0.0625 both ways at the PR head when the horizon is given. That matches −1/(padded width × batch): −1/(8·2) vs −1/(2·2). The PR reports 25 new tests, 5 of them failing on main. We get 25 passed at the head. At the merge base we get 13 failed: 5 assertion failures and 8 `AttributeError`s on a flag the PR adds | A *data-dependent* scale. It reweights micro-batches relative to each other, so it is not a global rescaling that Adam would absorb (THEORY §0) | – | Supports the classification: a "rescaling" whose constant depends on layout is a weight, not a scale |
| 21 | **Turn-level importance sampling for multi-turn agents, chosen deliberately.** SORL (SO-PPO, SO-GRPO) names "a granularity mismatch between token-level policy optimization and turn-structured interactions" as a source of instability in off-policy agent training and introduces turn-level importance sampling with clipping-triggered normalisation | Li, Elmahdy, Boyd et al., arXiv 2511.20718 (abstract read 2026-12-18). Also ATPO (in AT²PO, arXiv 2601.04767, abstract read 2026-12-19): "a turn-level learning objective that aligns policy updates with the natural decision granularity of agentic interactions" | The turn as the ratio unit, proposed as a design | Whether the turn unit arises by storage rather than by choice, and how its discrepancy from the episode unit scales with batch size | E7 measures the turn-vs-episode gradient discrepancy as bias plus variance; it does not evaluate SORL |
| 22 | **Gradient noise scale from two batch sizes**: E‖G_B‖² = ‖G‖² + tr Σ/B, so ‖G‖² and tr Σ are estimated from gradient norms at two batch sizes; B_noise = tr Σ/‖G‖² predicts the useful batch size | McCandlish, Kaplan, Amodei et al., arXiv 1812.06162 | **E7's n\* = tr Σ_G/‖b‖² is the same construction** applied to the discrepancy vector b instead of the gradient; E7's between-batch cross-product estimator is the U-statistic analogue of their two-batch estimator | – | The application to a representation-induced discrepancy, not the estimator |
| 23 | **PPO is not batch-size invariant** because of how it controls the update size; invariance is recovered by decoupling the proximal policy from the behaviour policy | Hilton, Cobbe, Schulman, arXiv 2110.00641 | Batch size interacts with clipping in policy optimisation | – | E7 asks a narrower question: whether one representation choice's effect shrinks with batch size |
| 24 | Bias accumulated by PPO's surrogate gradients over multiple epochs of minibatch updates can be controlled; convergence via random reshuffling | Doering, Schmidt, Melcher et al., arXiv 2602.03386 (abstract) | Accumulation of a systematic surrogate-gradient bias over updates | Bias from the ratio unit | E8's counterfactual accumulation measurement, on one small model |
| 25 | GSPO's length normalisation deviates "from the exact full-sequence IS correction"; cumulative-token alternative (CTPO). LUSPO: GSPO's loss has a response-length bias, corrected. SeeUPO: sequence-level agentic RL with convergence guarantees. Effective sample size to decide on/off-policy per batch | arXiv 2605.07331; 2602.05261; 2602.06554; 2605.12380 (abstracts) | The GSPO ratio and its length dependence are already under scrutiny | Representation (storage) dependence | – |

## What is definitely not new
- The observation that GSPO's ratio follows the stored row under step-wise training
  (#2).
- That segment count acts as an unintended weight, and the per-row-weight fix (#3, #4).
- The move-the-cut gradient test as a method (#5).
- Invariance testing of RL losses in frameworks (#6, #9).
- Segment-level ratios as an intentional algorithm (#7).
- Finding 008 (#14).

## What may be new, ranked by how much we would bet on it (revised after adversarial review 1)
An earlier ranking put "Proposition 4" first. The review showed it is 0·w = 0 and narrower
than stated: an additive old-log-prob shift undoes the clip decision. It is now a remark
(THEORY §5) and is not claimed as a contribution. "The unit effect is entirely a
clip-rate effect" is withdrawn as well: E3's own data show a reliable residual.

1. **The exact correction in a usable form:**
   - one scalar pair per episode, combined by scatter-add or all-reduce;
   - two delivery channels: the ratio, or a detached old-log-prob shift that needs no
     loss-code change;
   - the systems options: co-location, extra forward, graph retention;
   - a verl patch with guards and 121 tests.

   Probably obvious to some practitioners. We found it written down nowhere. This is
   engineering, not research novelty.
2. **The classification by fix (THEORY §2).** It distinguishes:
   - structural weights;
   - detached value weights, e.g. sequence-level rollout IS/RS, which are fixable per
     episode by weights;
   - differentiable dependence inside a clip, which needs a cross-row statistic;
   - advantage-level dependence.

   Not found stated. It is a classification, not a theorem.
3. **The drift-heterogeneity account.** Clip-status mismatch is governed by σ²(1−ρ)
   relative to ε, and is computable from logged log-ratios.
   - It is a textbook design-effect calculation, and **E3 does not validate it**
     (THEORY §4).
   - E6's arrays gave an out-of-sample check (exploratory, after the results were read):
     fitted on half the episodes, the model predicts the other half's mismatch with mean
     absolute error 0.053, against 0.054 for simply copying the other half's observed
     value. So it does no better than the trivial predictor on E6; it is not validated.
     E6 also shows mismatch is not monotone in drift (both units clip at large drift),
     which the account allows but which our preregistered P4 got wrong (0 of 4).
   - E4's arrays give the same check (exploratory, after the results were read): MAE
     0.058 against 0.071 for the trivial predictor, Spearman 0.60. That is modestly
     better than trivial on one model and tied on the other; still not validated.
4. **Fair-calibration evidence (E3, toy):**
   - E1's large fixed-hyperparameter gap is a tuning artefact in final reward.
   - A small reliable AUC gap remains after tuning (−0.4%).
   - Clip-rate matching leaves a reliable residual.
   - This cautions papers that compare ratio units at a fixed ε (#7). The toy's trust
     region is unnecessary, so it says nothing about where clipping matters.
5. **Measurements on real pretrained models.**
   - **E6 (Qwen2.5-0.5B-Instruct, preregistered, one batch).** The per-step storage
     effect on the GSPO gradient is of the order of minibatch sampling noise (D/N_mb
     0.34–0.92 over nine points, 0.53–0.63 at the decision point). It is never above the
     noise and never below a tenth of it. Novel only as a measurement. Neither #5 (a
     linear KL term, 0.926% relative L2) nor any work in this ledger reports the nonlinear
     clip part on a real model. Most of its conditions clip far more than production GSPO.
   - **E4 (GPT-2 124M, preregistered, one batch per dataset).** The same order: D/N_mb
     0.34–0.85 at all 12 points, sub-noise everywhere, 0.36 and 0.56 at the two
     in-band points. Inside verl's own loss on the same arrays, the correction makes the
     per-token credit difference exactly 0 (float64 arrays; parameter gradients agree to
     fp32 precision, D ≤ 1.6e-6). By the preregistered coherence rule the differences could
     accumulate over steps; that is flagged, weakly supported (3 pairs per run), and not
     measured.
   - Two models agreeing on one game family is a measurement, not a law. Neither
     replay is a training run.

## What would make this "actually interesting" to a frontier post-training team
- (3) holding on a real model, *and* evidence that clip-mismatch changes training at
  realistic scale. **Not shown yet.**
- A demonstration that a published comparison of ratio units (#7) reverses at matched
  clip rates. **Not attempted.** It needs those papers' setups.
