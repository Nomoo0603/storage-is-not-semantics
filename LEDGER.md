# Claim ledger (2026-12-15)

## Verdict first
1. **Our central claim is already known.** "On-policy gradient tests cannot see ratio, clip or
   sequence-ratio bugs" is the classic θ = θ_old identity. An off-policy per-token gradient
   check over ragged batches already exists as a released tool: **polgrad**. It compares the
   loss and ∂L/∂logπ in float64 on random batches whose `old_logprobs` sit up to 2 nats from
   `logprobs`, with Hypothesis property tests. Differential testing of distributed training
   against a single-device reference also exists: **TTrace/nnTrace**, which reports 11 known
   and 3 new Megatron bugs and is adopted by Megatron. So the **method** "test off the on-policy
   point" is not ours, and neither is "compare layouts against a reference".
2. **What is still unoccupied, as far as these searches reach:**
   - **The accounting unit.** When one agent episode spans several rows (segments, steps or
     siblings), per-row statistics silently change the objective. polgrad does not model
     packing or multi-turn segmentation. TTrace covers tensor/pipeline parallelism, not RL data
     semantics.
   - **The upstream path.** polgrad excludes advantage estimation and anything that depends on
     trainer state. We run the real rewards→advantages→loss→reduction code.
   - **No benchmark of real, fixed RL post-training gradient bugs** exists, so nobody has
     measured which test axes would have caught them. This is the gap that decides whether we
     have anything.
3. **Direction change.** We stop selling "on-policy blindness" as the idea. The bet becomes an
   empirical question we can settle on a CPU: of the real gradient bugs these frameworks
   already fixed, which ones would an on-policy test, a polgrad-style loss-only off-policy
   test, and our layout- and accounting-aware search each have caught, and how small is the
   smallest counterexample? See BET.md.

## A. Claims we currently make, labelled
Labels:
- **P**: proven, with assumptions.
- **R**: reproduced, with commit and command.
- **O1**: observed once.
- **S**: speculative.

| # | claim | label | evidence | the honest caveat |
|---|---|---|---|---|
| C1 | Unclipped GSPO: ∂L/∂logπ_t = −A·w·s_{u(t)}. On-policy every s = 1, so the segmentation is invisible; off-policy it changes the gradient | **P** (unclipped; s is the geometric mean of token ratios over the unit; per-unit weight w fixed) | MATH.md §3; `tests/test_harness.py` positive and negative controls | A corollary of surrogate = PG at θ_old (Kakade & Langford 2002; TRPO; PPO). **Not a contribution in itself.** |
| C2 | slime computes the GSPO ratio and OPSM KL per segment while rewards and loss weights are per rollout | **R** at slime 8ec3d9ed: `python repro.py` (ratio 0.8187×6 vs [1,1,1,0.6703×3]; R15 off-policy fail) | findings/001 | Whether per segment is *intended* in slime is unconfirmed. Only a maintainer can settle it. |
| C3 | miles does the same per sibling | **R** at miles 6a304fee: `python repro/miles_gspo_opsm_siblings.py` | findings/002 | **miles is a slime fork. C2 and C3 are one source, not two.** |
| C4 | SkyRL's step-wise KL loss is a mean over step rows: neither episode- nor token-weighted | **R** at SkyRL 22151940: `python repro/skyrl_kl_loss_stepwise.py` (total KL weight 4.0 vs 8.0) | findings/003 | An extension of the known SkyRL#1278. The effect is small at the default coefficient (**O1**, one config). |
| C5 | slime fully-masked rows (phantom token, REINFORCE++ crash) | **R**; **known** (slime#2560, opened 2026-11-25) | findings/004 | Not ours. |
| C6 | verl's Dr.GRPO divisor is the micro-batch padded width | **R**; **known** (verl#9130, and **polgrad registers the same deviation**) | findings/005 | Not ours. |
| C7 | slime drops trailing rollouts silently when the global batch does not divide; no length bias (H9 rejected) | **R**: `python repro/slime_dp_schedule_drop.py` | findings/006 | Dropping is intended (slime PR #2065); what remains is a validation gap. Low value. |
| C8 | In a toy model, per-segment GSPO ratios lose 3-8% of final reward vs per-episode, growing with off-policy-ness | **R** (toy): pre-registered, 20 paired seeds, `experiments/toy_gspo_segments.py` | experiments/RESULTS.md | **A hostile reading: this may be an eps-tuning artifact.** A per-segment geometric mean over fewer tokens has higher variance, so the same eps clips more. A per-segment eps retune was not run. Says nothing about slime at scale. |
| C9 | The clip fraction is the mechanism | **O1** (correlational, in the toy) | RESULTS.md table | Not tested causally (no clip-off ablation). |
| C10 | The harness rediscovered 4 known issues "blind" | **O1**, and **only partly blind** | history/REPORT.md item 4 | The relations were written knowing the aggregation-bug class (Dr.GRPO, SkyRL#1278). That makes it a plausibility check, not a held-out validation. |
| C11 | Framework gradient tests are on-policy, so they cannot see this | **S** | none | **Never measured.** polgrad's tests are off-policy by default. We do not know what verl's, TRL's or slime's own tests do. |
| C12 | SkyRL, prime-rl and NeMo RL pass every relation; one global normaliser is the safe design | **R**: `results/*.json`, `python -m unitprobe <adapter>` | MATRIX.md | Holds only for the configs probed. A negative result is kept. |
| C13 | The recurring class is "a per-row sequence statistic meets a multi-row episode" | **O1** across two code lineages (slime/miles; SkyRL) | 001-003 | Two lineages is thin. "Class" is a label, not a measured frequency. |
| C14 | It matters on a real model | **not established** | E2 drift was to run on an Apple-silicon laptop outside this container; nothing in `results/drift/` here yet | Every consequence claim stays toy-only until the drift numbers arrive. |

## B. What existed already (closest work, under its real names)
- **Train/inference log-prob mismatch → importance correction.**
  - Yao, Liu et al., "Your Efficient RL Framework Secretly Brings You Off-Policy RL Training"
    (blog, 2025) and the NeurIPS 2025 paper "On the Rollout-Training Mismatch in Modern RL
    Systems" (TIS).
  - Follow-ups:
    - IcePop (token masking outside a trust interval; used by GLM-5).
    - "Defeating the Training-Inference Mismatch via FP16" (arXiv 2510.26788).
    - "Rethinking Training-Inference Mismatch in LLM RL" (arXiv 2609.32444).
  - Relevance to us: real training is off-policy at every step, so a test at ratio = 1 is
    unrepresentative. **This is the motivation for testing off-policy, and it is theirs.**
- **KL estimator gradients.**
  - "k3 as loss" gives a biased gradient of reverse KL:
    - arXiv 2510.01555, "Rethinking KL Regularization in RLHF";
    - arXiv 2512.21852;
    - DeepSeek-V3.2, which importance-corrects k3;
    - the k3+ straight-through variant (2026).
  - Off-policy, "k_n as loss" without IS is biased. **This is a known off-policy-only gradient
    discrepancy class, which is the same shape as our C1.**
- **Loss aggregation and length normalisation.**
  - Dr. GRPO (Liu et al. 2025) and DAPO's token-level loss.
  - The transformers gradient-accumulation bug (Oct 2024): the Unsloth blog and the HF blog
    "Fixing Gradient Accumulation"; the fix uses `num_items_in_batch`.
  - arXiv 2604.23747 (SFT-then-RL) reports a loss-aggregation bug in OpenRLHF (a mean of
    per-micro-batch means) and a DeepSpeed CPU-offload optimizer that drops micro-batches. It
    says verl fixed its version in Nov 2025.
  - **Layout invariance as a test oracle is standard after the GA bug.**
- **Nondeterminism.** Thinking Machines, "Defeating Nondeterminism in LLM Inference" (He et
  al., Sep 2025): batch-invariant kernels, and `batch_invariant_ops` as the route to bitwise
  on-policy RL. If adopted, mismatch drift goes to 0, but multi-epoch PPO staleness and async
  actors remain.
- **polgrad** (PyPI 0.2.1, Jul 2026, one author).
  - Pure-tensor conformance testing of policy losses: loss value plus ∂L/∂logπ, float64,
    seeded ragged off-policy batches (`max_gap` = 2 nats), Hypothesis property tests.
  - verl and OpenRLHF losses vendored at pinned commits; TRL reimplemented.
  - Registers 3 "deviations", one of which is our C6.
  - **Does not cover:** advantages, KL-in-reward, data handling, packing, multi-turn
    segmentation, trainer state, any end-to-end pipeline, any historical-bug benchmark, or
    counterexample shrinking. It reports no framework bugs.
  - I read its `testing.py` and `conformance/harness.py` source (sdist, sha256 7939…a8f7).
- **Differential testing of training systems.**
  - TTrace (arXiv 2506.09280) / nnTrace (NeurIPS 2026): distributed vs single-device
    reference, intermediate-tensor alignment, Megatron adoption claimed.
  - TrainCheck (OSDI'25): inferred invariants, 18 of 20 real silent errors detected, 6 new.
  - D3 (TSE 2025): distributed equivalence rules; found a TorchRec sum-vs-mean gradient bug.
  - Hundal et al. (ICSE 2025): DRL implementations are not interchangeable (end-to-end only).
- **Bug corpora.**
  - Defects4ML and gDefects4DL are general deep-learning fault benchmarks.
  - A 2025 study of 308 distributed-training bugs covers DeepSpeed, Megatron and Colossal-AI.
  - "From RL Papers to Framework Code" (arXiv 2610.28027) tracks paper→framework inclusion,
    not bugs.
  - **I found no corpus of fixed gradient-semantics bugs in RL post-training frameworks.**
- **Forks.** slime→miles is one lineage. verl→(several forks) is treated as one lineage too.

- **Added session 2b (2026-12-15): verl is adopting the same idea upstream.**
  - verl #8984 (open) tests a linear session for invariance to where it is cut into rows,
    as a relative-L2 change of the policy gradient. That is our accounting relations
    R15-R18.
  - verl #8637 (open) adds parametrised minibatch-invariance tests over every registered
    policy loss. That is our layout relation R12.
  - Neither is a bug corpus or a cross-framework benchmark. But "metamorphic invariance
    tests for RL losses" is no longer something we can call novel as an idea, even inside
    one framework.

## C. Would an experienced RL researcher call our central result obvious?
**Yes.**
- "At ratio = 1 the clip and the importance weight are inert, so an on-policy test cannot see
  them" is first-week PPO knowledge.
- polgrad's default batches are already off-policy.
- The GSPO-per-segment instance is a specific consequence. "The sequence ratio must be
  computed over the same unit the reward is assigned to" would read as correct but
  unsurprising once stated.
- What is **not** obvious:
  - **(i)** how often real, shipped, fixed bugs needed an off-policy or layout perturbation to
    show up at all;
  - **(ii)** that multi-row episodes (agentic, multi-turn, compaction, sub-agents) create a new
    axis, the accounting unit, that conformance tools do not model;
  - **(iii)** whether any of it changes learning at realistic drift.
- (i) and (ii) are measurable here. (iii) needs real-model drift numbers.

## D. The most valuable thing hiding in our results
1. **The accounting unit as a test axis.**
   - Three independent mechanisms already break it:
     - a sequence ratio per row (slime/miles);
     - a row-mean KL (SkyRL C4);
     - per-row normalisation (SkyRL#1278, known).
   - The three frameworks that pass (SkyRL token_mean, prime-rl, NeMo RL) all use one global
     normaliser.
   - That is a design rule a lab could check in one test. It matters more as trajectories
     from production agents get split across rows.
2. **The real-code extraction machinery** (AST extraction at pinned commits, loud stubs, one
   subprocess per adapter). It makes a historical-bug benchmark cheap: check out the
   pre-fix commit and extract the same function. No one else runs *historical* code.
3. **The negative results** (C12): the converged "global normaliser" design.

## E. The open questions that decide whether we have something exceptional
- **Q1, decidable today on a CPU.** Over real, already-fixed gradient bugs in RL post-training
  frameworks, what fraction is:
  - (a) invisible to an on-policy, single-layout test;
  - (b) invisible to a polgrad-style off-policy loss-only test at fixed layout;
  - (c) caught by a layout- and accounting-aware differential search;
  - and how small is the shrunk counterexample?
  - If (b) already catches nearly everything, our method adds nothing, and we say so.
- **Q2, needs a real model.** At realistic drift (bf16 rollout vs fp32 trainer; one optimizer
  step), how often do accounting-unit discrepancies flip a clip or mask decision?
- **Q3, needs a maintainer.** Is per-segment GSPO in slime intended? (Needs maintainer contact; not done.)

## F. The day-one question
"If someone solved this in ten minutes, what should we have searched for?" The answers:
- polgrad;
- "conformance test policy loss";
- "differential testing distributed training reference" (TTrace/nnTrace);
- "invariant inference training" (TrainCheck).

We now cite all of them. Searching "RL framework bug benchmark", "silent bugs RLHF
frameworks" and "gradient bug corpus post-training" found nothing that occupies Q1.

## G. Session-2 answers (added after the benchmark; see benchmark/RESULTS.md)
- **Q1, answered on 8 built bugs (+2 qualifying, not built).** Real fixed bugs; labels as
  in section A.
  - (a) Invisible to an on-policy, single-layout reference test (A0): **6 of 8**. A0 caught
    skyrl-1353 and openrlhf-gspo. *Reproduced* (seeded, re-runnable).
  - (b) Invisible to the polgrad-style off-policy, fixed-layout reference test (A1): the same
    6. Off-policy points added no detection. *Reproduced.*
  - (c) Caught by the layout- and accounting-aware search (A3): **6 of 8**. Misses:
    slime-2247 (dual clip: the probe points rarely cross ratio > 3) and verl-5366 (a pure
    1/dp rescaling, which the method counts as `scale` by design). *Reproduced.*
  - Shrunk counterexample: 2-4 response tokens, median 3. *Reproduced.*
- **C11 ("framework tests are on-policy") is still unmeasured.** The benchmark makes it
  less important: on these bugs, the axis that mattered was layout and accounting, not the
  policy point.
- **New claims, labelled:**
  - G1. Hand-declared metamorphic relations are false-positive prone in this domain: 4 FPs.
    *Observed* (each traced in LOG.md).
  - G2. Calibrating declared relations against the declared reference removes the FPs that
    lie inside the modelled objective (3 of 4). *Observed once, retrospective.*
    **Session 2b:** it held on a pre-registered held-out set: 4 built bugs, 0 unexplained
    flags on fixed code (benchmark/HELDOUT.md). *Observed, small n.*
  - G4. A greedy shrinker that checks only the buggy side can drift to a different defect.
    That happened for 1 of 9 counterexamples (slime-1372). A differential shrink fixes it.
    *Observed.*
  - G3. NeMo RL's one-pass float32 group std is rounding-dominated for near-equal groups.
    *Reproduced* with the real function; known class; training impact *speculative*.
- **Q2** (Mac drift): still open; `results/drift/` absent in this container.
- **Q3** (maintainer): unchanged; nothing sent.
