# NEXT

## Session 2b (continued): the held-out test, in plain words
**Still no frontier-lab-grade new finding.** What changed this session is that the method
was tested on bugs it had not seen. It passed one small test. That is the whole news.

1. **Pre-registered held-out test of rules v4** ([benchmark/HELDOUT.md](benchmark/HELDOUT.md),
   commit `4333f71`, written before any held-out run).
   - Frozen file hashes are still valid at HEAD. The exception is `spec.py`, which only grew,
     as allowed: +36 lines, 0 deleted, for slime's REINFORCE++ returns. Tests pass, 29/29.
   - Five bugs were selected round-robin and 4 were built. TRL #4454 counts as a miss in
     every arm because it is not built: its filtering sits inside the generation method.
   - prime-rl #4465 was screened out as a precision-only fix (MXFP8). It is logged as a
     blind spot of the method.
   - **Detections:** A0 1/5, A1 1/5, A2 3/5, **A3 3/5**, A3on 3/5.
   - **Kill rule: v4 survives.** The only flags on fixed code were OpenRLHF df78645's R12
     and R14. A later upstream fix (c5bebd1) clears them, as predicted before the run.
     Nothing else fired on any fixed side.
   - **Generalisation bar** ("say so if A3 catches fewer than half"): not triggered, 60%
     against 75% on the built set.
2. **Read the result narrowly.** The hostile reading is in HELDOUT.md §Verdict:
   - n = 4 built. One more false positive would have killed v4.
   - Two of the three A3 catches are the same defect, the "mean of per-micro-batch token
     means": OpenRLHF df78645 and SkyRL #1296, with identical oracle counts.
   - On held-out bugs **A3 = A2**. Every catch beyond the reference came from layout
     relations (R12/R13). The accounting and reward relations added nothing.
   - Off-policy points added nothing, again (K-D).
   - The method's largest known gap is **pure rescalings** (verl #5417, the third such bug
     after verl-5366 and TRL #6024).
3. **The shrinker can drift to a different defect** (found by a post-hoc validity check,
   `benchmark/shrink_validity.py`).
   - Valid for 8 of 9 checked counterexamples. Every built-set size (2-4 tokens) holds.
   - slime-1372 is the exception: its 2-token shrunk batch also fails on the *fixed* commit.
     The shrinker had walked onto equal rewards, where slime's float32 whitening cancels.
   - A differential shrink (accept a candidate only if pre fails and fixed passes) gives
     3 live tokens.
   - **Lesson:** a shrinker must check the fixed side at every step, not only at the end.
4. **slime float32 whitening, measured with the real function** (findings/007 addendum;
   `experiments/slime_whiten/raw.txt`). Measured on near-equal inputs:
   - s/m = 1e-3: median relative error ~4e-2;
   - s/m = 3e-4: 12-15% of trials give NaN;
   - s/m = 1e-4: 30-33% give NaN;
   - a constant 0.7 at n ≥ 4096: every output is NaN.

   **It is known upstream** (slime PR #2526, open), so this is corroboration of finding
   007's class, not a new finding. Nothing was posted.

5. **Live-bug hunt, first result: finding 008 (verl V1, multi-output sessions).**
   - When sequence-level rollout rejection sampling (RS) rejects a session's *final* output,
     verl's multi-trajectory GRPO gives every *other* output of that session advantage 0.
     Their PG credit is exactly 0, yet their tokens stay in the token-mean denominator.
   - Rejecting an earlier output does not do this.
   - Reproduced with verl's real functions:
     - at main `91b5caeb` and at our pin `6e278ed7`;
     - at the heads of all 4 open PRs that rework this function (#8742, #8754, #8882,
       #8984).
   - The argmax mechanism was noted in a fork PR (Jackie2049/verl#7). The RS trigger and
     the effect on sibling outputs were not reported anywhere I could find on 2026-12-15.
   - **Update 2026-12-16, corrected 2026-12-17: known upstream before us.** A CodeRabbit
     review comment on open PR #8754 identified it at 2026-12-15T02:05Z, about 14.5 h
     before our write-up. The PR author then pushed a fix with a test (`0d0c17b1`,
     2026-12-16T02:30Z). Our reproducer passes on it (LOG 23).
     - Main is still affected.
     - Do not file an issue: it would be a duplicate.
   - **It is real but niche.** It needs V1, multi-output agent loops, GRPO and decoupled
     RS. Frequency and training impact are unmeasured.
   - **This is not the headline finding you asked for.** It is the kind of thing you would
     report as a small, precise issue.
   - Also found: verl contributors are already writing our kind of invariance tests (#8984
     "move the cut", #8637 minibatch invariance). See LEDGER.md B; it lowers the novelty of
     the method as an idea.

### What to do next (in order; replaces the list below where they conflict)
1. **Decide: write up a benchmark, or stop.** The evidence now supports a modest claim:
   "on real RL-loss bugs, layout relations catch the gradient-accumulation/DP aggregation
   class on-policy with 3-token counterexamples; reference checks at one layout catch only
   semantic bugs; hand-declared relations need calibration; pure rescalings are invisible."
   - It is a workshop/dataset-scale result, not a "check your trainer" headline.
   - My recommendation: write it up only as a workshop/dataset-scale note. Its novelty over
     the GA-bug folklore is the corpus and the false-positive accounting, not the oracle.
2. **If continuing the method, grow the held-out set before adding features.** The weakest
   point is n.
   - The next 3-5 bugs go to a *second* frozen round. Use the same rules and add any new
     relation only before that round.
   - Prioritise defect classes that are not GA/DP aggregation, so A3 > A2 can be tested at
     all.
3. **A scale-sensitive mode** for pure rescalings. Three real bugs need it. It must be
   pre-registered and validated on bugs outside those three, or it is fitted.
4. **The live-bug route** (the only route to the finding you asked for): verl's
   multi-trajectory and compacted-rollout paths (#8515, #8741, #8754, #8882; session-1
   list below). These are new code with no fix history yet, which is where a live
   aggregation bug would be.
5. **Real-model drift run** (`results/drift/`): still absent here. It is still the only route
   to level-4 evidence for findings 001-003.
6. **Outreach:** nothing sent.
   - A comment on slime PR #2526 with the measured NaN table would help the maintainers,
     but it needs your approval. A draft can be written on request.
   - ~~Finding 008 is the most fileable item we have.~~ **Superseded 2026-12-16: verl PR
     #8754 now fixes it (LOG 23); no issue.**
     - Optional, needs your approval: a short comment on #8754 saying the fix also covers
       the GRPO case under seq-level RS, with `issue_snippet.py` and its pre/post output.
     - verl's policy requires that you, as submitter, can defend it, and that AI assistance
       is disclosed.

---

## Session 2 (v2 prompt): the plain answer
**No single finding of the kind you asked for exists yet**, meaning one that makes a
frontier-lab engineer say "we should check our trainer". What session 2 did produce, all of
it real, reproducible on CPU, and labelled:

1. **A benchmark of 8 real, fixed gradient bugs** from 6 codebases: slime ×2, SkyRL ×2,
   prime-rl, OpenRLHF, transformers and verl. Each runs the *same* test code at the pre-fix
   and post-fix commit on real framework code. I found no prior corpus of this kind
   (LEDGER.md B). This is the durable contribution.
2. **A measured answer to Q1, "which test axes catch real bugs?"**
   - A reference check on one canonical batch layout (A0/A1, the polgrad style) caught
     **2 of 8**.
   - Adding layout axes (grad-accum split, DP split, padding) and accounting axes (an
     episode spread over rows) caught **6 of 8**.
   - Every catch came with a counterexample shrunk to 2-4 response tokens.
   - **No catch needed an off-policy point.**
3. **A negative result about the method.**
   - Hand-written declarations of "which relations are invariances" produced **4 false
     positives**: 3 on post-fix code and 1 on a negative control.
   - So the method *as specified* is dead by the pre-registered kill criterion K-C.
   - A mechanical repair, calibrating each relation against the declared reference
     (rules v4), removes the 3 that lie inside the modelled objective without losing a
     detection.
   - It is **retrospective** (written after reading all 8 bugs) and has a known blind spot:
     FP #4, an objective feature spec.py does not model.
4. **Finding 007** (NeMo RL): the GRPO group std uses the one-pass float32 formula, so near-
   equal groups get a rounding-dominated std, sometimes exactly 0.
   - Found by a negative control and measured with the real function.
   - The class is known to NeMo RL (#4158, #5092); this is the residual near-equal case.
     Low severity, training impact not established.

Kill criteria (BET.md), stated plainly:
- K-A (≥ 5 bugs): **survives**, 8 built and 2 more qualifying but not built.
- K-B (A1 catches all but ≤ 1 of A3's): **survives**. A1 missed 4 of A3's 6.
- K-C (A3 ≥ 60% and no unexplained false positives): **killed** by FP #1-#4.
- K-D (≥ 80% of A3's catches also on-policy): **killed**, 6/6 on-policy. "You must test
  off-policy" dies as a headline. That also undercuts session 1's blog framing, which now
  carries a superseding note.

## What the evidence says to do next (in order)
1. **Validate rules v4 on held-out bugs.** This is the decisive experiment. *(Done in session 2b: v4 survived; see above and benchmark/HELDOUT.md.)*
   - v4 is frozen: logic in commit `a91d6e1`; `d48ce58` only adds an optional `spec`
     argument (`benchmark/common.py::calibrate`).
   - Take 3-5 bugs from SCREENING.md "Listed, not screened" that nobody has read yet. Build
     them with the same hybrid pattern and run `UNITPROBE_RULES=4 python -m benchmark.run`.
   - If v4 raises any false positive on a post-fix commit, v4 dies too. Say so and stop
     adding rules.
   - Each bug takes about 30-60 min to build on this CPU. No GPU needed.
   - **Held-out candidate #1, already screened (the diff was read after v4 was frozen):**
     OpenRLHF `df78645` (2026-05-03), "align token loss aggregation".
     - Pre-fix: `masked_mean` per micro-batch.
     - Post-fix: `aggregate_loss` = sum / `batch_num_tokens` × dp_size, where the token count
       is the *micro-batch's* mask all-reduced over DP only (`utils/loss_utils.py:32-35`
       @df78645).
     - If DeepSpeed's `engine.backward` divides by GA steps (verify from DeepSpeed's source;
       I have not), the post-fix static-batch path is still a mean of per-GA-step token means.
     - OpenRLHF HEAD (`83b31ec`) normalises over the whole GA window
       (`iter_grad_accum_global_norm`, `_optimizer_step_loss_norm`), so this is a two-stage
       fix and no live bug.
     - Expected under v4: pre fails R12 and R13; post fails R12 only, which is legitimate
       because a genuine remaining bug was fixed later; HEAD is clean. Find the second fix
       commit with `git log -S"_optimizer_step_loss_norm"` in OpenRLHF.
2. **Decide whether to write it up as a benchmark** (a workshop paper or a dataset release).
   - Its claim would be: "Reference checks at one layout miss most real RL-loss bugs;
     layout and accounting axes find them on-policy with tiny counterexamples; hand-declared
     metamorphic relations are false-positive prone unless calibrated."
   - That is modest and supported. It is not a "your trainer is broken" headline.
   - Prerequisite: step 1, and ideally 10+ bugs.
3. **When `results/drift/` exists** (real-model run), add it to findings 001-003.
   - It is the only route to level-4 evidence for the session-1 class.
   - Nothing in session 2 depends on it.
4. **Outreach, only with your approval at each step.**
   - The session-1 drafts (001-003) are unchanged and still consistent. Their claims are
     about one ratio-unit class, where off-policy *is* required, and K-D does not contradict
     that.
   - 007 has a short draft note; it is low priority.
   - Nothing has been sent.
5. **Generator gaps** shown by the misses (post hoc, so only validate on held-out bugs):
   - probe points aimed at clip boundaries (slime #2247, dual clip);
   - groups with identical prompts (NeMo RL #3882);
   - a scale-sensitive mode for bugs that are pure rescalings (verl #5366, TRL #6024). It
     matters with gradient clipping or SGD; under Adam it is usually benign.

## Compute
None needed for any of the above. Everything ran on this CPU container (the transformers
Trainer SUT is the slowest, ~25 min for both sides). No spending was proposed or done.

## Deviations to disclose (also in benchmark/SCREENING.md and LOG.md)
- The screening order was round-robin and quick-to-build first, not the declared order.
- Reference objectives added after the freeze: `nll` (transformers-ga), `dppo_binary` and
  `logratio_sq` (prime-2562).
- Counting rule (an oracle counts only if it fails pre-fix and never post-fix) was fixed
  after seeing the data.
- Two harness errors were found and fixed in the transformers SUT (tuple output; leaf
  domain). Both are logged with raw evidence.

---

# NEXT (session 1, kept for the record)

## Is the direction weak?
**As a bug hunt across many frameworks: yes, mostly.** After six adapters (plus miles at
function level), every failing cell was one of three things:
- known (open issues or PRs, often only weeks old);
- documented;
- an instance or extension of the class you had already found.

Maintainers fix accounting bugs quickly, and several are fixing exactly these right now
(slime#2560, verl#9130 and #9184, SkyRL#1432). A generic "run the matrix, file what fails"
programme would mostly duplicate their work.

**As a niche, "experience-to-gradient fidelity": no.** The one class that keeps recurring is
**sequence-level statistics computed per row while the episode spans several rows**:
- GSPO ratio and OPSM KL in slime and miles;
- sequence_mean, GSPO and the KL loss in SkyRL step-wise mode;
- verl is now adding multi-trajectory and compacted-rollout paths (#8515, #8741, #8754, #8882).

New agentic features keep re-creating it, and on-policy tests provably cannot see it. That is a
defensible specialty, provided the evidence moves from "the gradient differs" to "it matters".

## Say directly: what in the instructions held the work back
- **Breadth before depth.** "8 adapters in order, then triage" put most of the time into
  adapters that confirmed known behaviour. The valuable outputs were the targeted repros and
  the consequence experiment. Next time, triage and do consequences after each adapter, and
  stop adding frameworks once the pattern is clear.
- **The missing starting materials.** The zip, `moat_thesis.md` and the 33 tests were absent,
  and recreating the baseline took the first part of the session.

## Next steps, in order
1. **Run `experiments/drift_qwen.py` on an Apple-silicon laptop** (runtime not measured; a guess is 20-40 min on an M2 with
   Qwen2.5-0.5B-Instruct, 64 episodes). It gives the first level-4 number: how often real drift
   (bf16 vs fp32, one Adam step) flips a GSPO clip or OPSM mask decision between the segment
   unit and the episode unit. If it rarely flips, say so in the write-up; that is a real result.
2. **Write the miles adapter** (copy slime's; about 2-3 h). That turns 002 into a full-path
   cell.
3. **Decide on outreach, with your approval at each step.** Options:
   - (a) the slime issue (001 draft) with the toy plus drift evidence;
   - (b) the miles issue (002 draft);
   - (c) a comment on SkyRL#1278 (003 draft);
   - (d) the partial-rollout trigger comment on slime#2560 (004).

   Suggested order: (c), the smallest and most clearly scoped, then (a) and (b) together.
4. **Widen where the class is most likely to recur:**
   - verl's multi-trajectory session reduction and "GRPO segment advantage for compacted
     rollouts" (#8515), together with its GSPO and seq-mean modes;
   - rollout-correction presets that use sequence-level statistics (Seq-MIS and Geo-RS, verl
     #8020).

   Add one relation: R19, a TIS / rollout-log-prob mismatch probe with `logπ_rollout ≠ logπ_old`.
5. **Run the two-feature combinations not yet run:** GSPO with TIS, OPSM with partial rollout,
   KL with step-wise and micro-batching.
6. **Do the two teach-back exercises in findings/001 and 003.** The 10-line per-rollout
   `compute_gspo_kl` is the shortest path to a patch you can defend line by line.

## Parked
- OpenRLHF and ROLL adapters (pinned in frameworks.lock, not started).
- A per-segment eps retune in E1 (would answer "does retuning close the gap?").
