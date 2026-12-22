# Benchmark log (chronological, nothing removed)

1. **af9962a: method frozen.** BET.md, difftest.py, spec.py and the toy controls.
2. **Declaration rules written.** `benchmark/common.py: declare()`, rules v1. Written after
   reading exactly one fix diff (slime #2457), before any other.
3. **slime-2457.**
   - pre: caught by A3 only (R15, on-policy), shrunk to 3 tokens / 2 episodes.
   - post: 0 flags.
4. **slime-2247.**
   - pre: missed by every arm.
   - post: 0 flags.
5. **skyrl-1353.**
   - pre: caught by every arm (ref, on-policy, 2 tokens).
   - **post: A3/A3on flag R07 on 58/60 and 56/60 trials. FALSE POSITIVE #1.**
     - Cause: declaration rule v1 claimed R07 ("duplicate rollouts within a group" is a pure
       rescaling) for an objective with a KL loss. Duplication rescales the std-normalised
       PG term (Bessel factor) but not the KL term, so R07 is not an invariance there.
     - This is an oracle error, not a remaining SkyRL bug.
     - **Per K-C as written, the method as specified is killed by this.**
     - Correction (post hoc): rules v2 claim R07 only without a KL loss. Every result from
       here on uses v2. v2 is validated only on bugs read after this entry (listed below as
       "v2-held-out").
6. **skyrl-1507.**
   - pre: caught by A3 only (R15, on-policy), 4 tokens / 2 episodes.
   - post: 0 flags. (Run under v1; R07 was not involved: no KL.)
7. **prime-2562** (v2-held-out; reference **post hoc**: dppo_binary + logratio_sq were added
   to spec.py after reading this fix).
   - pre: A0/A1 miss. A2 catches (R13, DP=2, on-policy, 3 tokens / 2 episodes). A3 and A3on
     also catch.
   - **post: A3 flags R11 (reward ×4 should rescale the gradient) on 41/60 trials, all
     off-policy. FALSE POSITIVE #2.**
     - Same root cause as #1: reward rescaling rescales the advantage term but not the Kimi
       (log-ratio)² KL loss. That KL has zero gradient on-policy, which is why only
       off-policy trials flag.
     - Rules v2 fixed R07 only and should have generalised. **K-C is violated again, by v2,
       on a bug that was held out for v2.**
     - Correction (post hoc): rules v3 claim R09/R11 only without a KL loss.
   - The lesson, recorded as a finding about the method: metamorphic relations on the
     *reward* side are only invariances of the full objective when **every** loss term
     transforms the same way. A declaration has to be checked term by term.
     Layout and accounting relations do not have this problem: they are invariances of any
     objective defined on episodes.
8. **openrlhf-gspo** (OpenRLHF 1b23ecf; v2-held-out; reference `gspo_seq` already existed in
   spec.py before this bug was read).
   - pre: every arm catches, including A0 (ref, on-policy, 3 tokens / 2 episodes; err 0.33).
     A token-mean GSPO differs from the paper's sequence mean on any batch with unequal
     lengths, so no special axis is needed.
   - post: 0 flags in every arm.
9. **transformers-ga** (transformers 4.45.2 vs 4.46.0, real `Trainer.train()`; reference
   **post hoc**: spec `pg="nll"` added for it).
   - First full run: **60/60 errors in every arm, discarded as a harness error.** The leaf
     decoder returned a tuple; 4.45.2 reads `outputs.past_key_values`. Error text:
     `AttributeError: 'tuple' object has no attribute 'past_key_values'`.
   - Fixes, both in the glue: (a) return `BaseModelOutputWithPast`; (b) one table leaf per
     (row, position) instead of per token id. The old indexing would alias repeated token
     ids (e.g. under R07 duplication) and double-count them in the surrogate.
   - 2-trial smoke test after the fixes: pre is caught by R12 (A2, A3, A3on); post is clean.
     The full 60-trial run follows.
   - Precision note: 4.45.2/4.46.0 cast logits to float32 (`logits.float()`), so this SUT is
     exact only to ~1e-7 relative. That is below RTOL = 1e-5.
10. **verl-5366** (verl 3671d37f; read after rules v3, so v3-held-out).
    - **Pre-registered before running:**
      - The pre-fix bug is a pure 1/dp gradient rescaling. The frozen method counts that as
        `scale`, not detection, so the expected result is a **miss in every arm, with `scale`
        under R13/R14**, and a clean post-fix.
      - If anything other than R13/R14 fires, or post-fix flags, that is reported as is.
    - Configuration: the constant `loss_scale_factor` = 16, the only setting the post-fix
      code accepts.
    - The other changed behaviour (default `loss_scale_factor=None` → padded width) now raises
      post-fix. It is not tested here: the post-fix SUT would only error.
    - **Result (v3):** pre A3 1/60 and A3on 1/60; post A3 1/60 and A3on 1/60. The same
      trial (t25) and the same oracle (R07) on both sides. Every other arm: 0. No `scale`
      under R13/R14 was recorded in the summary line; see entry 11 for why that is expected.
11. **FALSE POSITIVE #3** (verl-5366 post, rules v3, a bug held out from v3).
    - R07 flagged trial 25 on post-fix code with err 1.10e-5, just above RTOL 1e-5.
      Counterexample: 2 groups / 4 episodes / 6 tokens, σ = 0, rewards
      [0.7327, -0.1878 | 1.3259, 1.3707].
    - Root cause: on that batch the **declared reference objective itself** fails R07:
      `check("R07", reference)` gives err 1.102e-5 with `adv_eps = 1e-6`, and err 2.5e-14
      (pass) with `adv_eps = 0`.
    - Why: GRPO divides by (std + eps). Duplication changes the std by the same factor in
      every group but leaves eps alone, so groups with a small std get a slightly different
      factor. R07 is then only approximate. Across the 60 benchmark trials the reference fails
      R07 on t25 only.
    - So the pre-side "detection" is this same false positive, not a detection of #5366.
      verl-5366 counts as a **miss** in every arm.
    - **K-C is violated a third time, now by v3 on a bug read after v3.**
    - All three false positives have one shape: a hand-written declaration claimed a
      relation that the declared reference objective does not satisfy.
    - Mechanical fix, **rules v4** (written now, after FP #3, before any v4 run):
      - Start from the *unpatched* v1 hand rules.
      - Run every claimed relation against `spec.reference_loss(declared spec)` on 300
        calibration trials (A3 generator, SUT domain, seed 1; the benchmark uses seed 0).
      - Drop any relation that fails or errors.
      - The code under test is never called during calibration
        (`benchmark/common.py::calibrate`).
    - All 8 bugs are re-run under v4. v4 is **retrospective** on these 8 (all were read before
      v4). It answers one question: "would calibration from the start have prevented FP #1–#3
      without losing detections?" It is not a held-out validation.
12. **Negative controls (K-C), first run under v3**
    - SkyRL grpo/token_mean: 0 flags. SkyRL rloo/token_mean: 0 flags.
    - **prime-rl grpo/ipo/token (default): A3 and A3on flag R11 on 11/60 trials. FALSE
      POSITIVE #4.**
      - Shrunk counterexample: 1 group, 2 episodes, 2 tokens, σ = 0, rewards [0.973, 1.208].
      - Reward ×4 gives [3.89, 4.83]: every rollout is ≥ 1, so the group is "solved-all" and
        is dropped. This is documented: prime-rl `docs/algorithms.md:378`, "never train on
        solved-all (every trainable rollout has `reward >= 1`) or solved-none ... groups".
      - My control declaration had already removed R10 for this documented threshold, and
        missed that R11 crosses the same boundary. It is my declaration error, not a prime-rl
        bug.
      - **v4 calibration cannot catch this class.** spec.py has no solved-group filter, so the
        structural reference satisfies R11. The residual weakness of the method: any
        documented non-linearity of the objective that spec.py does not model must still be
        declared by hand, and hand declarations failed 4 times out of 4 opportunities to
        fail.
      - Evidence kept: `results/control-prime-rl-FP4-evidence_v3.json.keep`.
      - Correction (post hoc): remove R11 for this control, with the same documentation
        citation.
    - NeMo RL controls crashed at import when run in the same process as the SkyRL/prime-rl
      adapters (`'ray' is not a package`: conflicting stubs). This is a harness error, not a
      result. The controls are now one subprocess each.
13. **Negative controls, rerun (one subprocess each)**
    - Under v3 with the corrected prime-rl declaration: SkyRL grpo/token_mean 0;
      SkyRL rloo/token_mean 0; prime-rl default 0; NeMo RL dr-grpo (no std) 0.
    - **NeMo RL grpo-nokl/no-loo: A3 and A3on flag R10 (reward + 3) on 6/60 trials.**
      Counterexample: 2 groups, 4 episodes, σ = 0, rewards [0.733, -0.188 | 1.326, 1.371];
      err 1.67e-3. This is the small-spread group from FP #3.
    - **Traced to the code, not the declaration.**
      - NeMo computes the group std as `sqrt((E[r^2] - E[r]^2) * n/(n-1))`
        (`nemo_rl/algorithms/utils.py:235-242` @ecdd5930) on float32 rewards. The trainer
        builds rewards with `torch.tensor(python floats)` (`experience/rollouts.py:1071,1620,
        3643`); `rollout_reassembler.py:1452` makes the float32 explicit.
      - Shifting rewards by +3 makes the one-pass formula cancel catastrophically. The
        float64 reference passes R10 on the same batch.
    - Measured with the real function: `experiments/nemo_std/measure.py`, raw output in
      `experiments/nemo_std/raw.txt`.
      - The relative std error grows like eps32 · (mean/spread)^2.
      - G = 8, spread/|mean| = 1e-3: median 4e-2, p99 0.3–0.9.
      - spread/|mean| = 3e-4: median 0.5–0.9, and **30–40% of groups get std = 0**. Those
        groups are then left on the raw reward scale (`normalize_mask = std > 0`).
    - **Prior art: the class is known to NeMo RL.** #4158 (8535caefc, 2026-09-21)
      documents FP32 rounding from "the difference between the square of the mean and the
      mean of the square". It skips normalisation only for *exactly* equal groups and states
      "Small std that is not a consequence of rounding errors will not be skipped". #5092
      (3a276d5aa, 2026-12-01) adds an opt-in two-pass `full_group_std` (LOO only).
    - **New, and narrow:** near-equal groups below spread/|mean| ≈ 1e-3 still get a
      rounding-dominated std, sometimes exactly 0. That only matters for continuous rewards
      (reward-model scores with an offset), never for 0/1 rewards. Training impact: not
      established. Draft: `findings/007-nemo-rl-float32-group-std.md` (low severity).
    - For K-C this flag is traced to a genuine (minor, numerical) deviation, so it is **not**
      counted as an oracle false positive. K-C is triggered regardless (FP #3, FP #4).
    - Same formula elsewhere: slime `utils/distributed_utils.py:156-158` (global advantage
      whitening, float32, batch-level, so spread ≪ |mean| is unlikely; not measured); verl
      `rollout_corr_helper.py:496` (a metric only).
    - The adapter records the NeMo commit as "unknown" (`git_head` failed); frameworks.lock
      pins it.
14. **Rules v4 (retrospective, all 8 bugs).**
    - FP #1 (skyrl-1353 post): calibration drops R07 (KL); post is now 0/60.
    - FP #2 (prime-2562 post): calibration drops R11 (KL); post is now 0/60.
    - FP #3 (verl-5366 post): calibration drops R07 (adv_eps ≠ 0); post is now 0/60.
    - The `nll` R08 hand exception is dropped by calibration automatically (err 0.69 on the
      reference).
    - transformers-ga: the v4 calibrated relation set is identical to v3's, so its v4
      results are derived from the v3 run (seeded trials, same oracle list) and marked
      `derived_from_v3`.
    - **Pre-fix detections unchanged** for every bug (see RESULTS.md).
    - Caveat: v4 cannot see objective features that spec.py does not model (FP #4, prime-rl's
      solved-group threshold).
15. **transformers-ga, full run 1: harness artifact in the off-policy arms, discarded.**
    - Pre side, v3: A0 0/60, **A1 11/60 (ref, σ 0.3, err 1.0)**, A2 48/60 (R12, σ 0,
      3 tok), A3 50/60 (R12), A3on 48/60 (R12).
    - The A1 flags cannot be the GA bug: the canonical layout has one micro-batch.
    - Cause: the leaf decoder represents log π = a through hidden [a, log(1 − e^a)], which is
      valid only for a < 0. At σ = 0.3, perturbed leaves reach +0.35. In exactly 11/60 A1
      trials some leaf is ≥ −1e-6, and those are the 11 flags. A0 has 0 such trials.
    - Fix (post hoc, glue only, identical at both versions): such trials are `na` for this
      SUT. The R12 detections are on-policy (σ = 0) and do not depend on it.
    - The post side of this run was stopped before it finished. Both sides are rerun. Raw
      artifact run: `results/transformers-ga_pre_v3_leaf-artifact.json.keep`.
    - Lesson: a SUT built on a *model* (not a loss function) has a smaller input domain than
      the generator assumes (log-probs must be < 0). Probe points should respect it.
16. **transformers-ga, final (v3, leaf domain restricted).**
    - pre, trials flagged by any oracle: A0 0/60; A1 0/60 (11 trials `na`: the
      out-of-domain leaves); A2 40/60; A3 42/60; A3on 48/60. R12 alone fires on 40, 40 and
      46 trials (A2, A3, A3on); R16 fires on the same counts. RESULTS.md cells show the
      count for the named oracle, not the any-oracle total. First detection is R12 at σ = 0,
      shrunk to 3 tokens. 0 errors.
    - post: 0 flags in every arm.
    - v4 results are derived from this run (identical relation set; see entry 14) and carry
      `derived_from_v3` in their JSON.
17. **Final tally** (`python -m benchmark.aggregate --rules 3 --rules 4` → RESULTS.md):
    - A0 2/8, A1 2/8, A2 4/8, A3 6/8, A3on 6/8. With the 2 qualifying, unbuilt bugs: A3 6/10.
    - The A3-only catches are prime-2562 (R13), transformers-ga (R12), slime-2457 (R15) and
      skyrl-1507 (R15). Shrunk sizes 2-4 tokens, median 3.
    - K-A survives. K-B survives (A1 misses 4 of A3's 6). K-C is killed for the method as
      specified (FP #1-#4). K-D is killed (6/6 on-policy).
    - v4 (retrospective) shows no post-fix false positive and no untraced control flag. It
      is not validated; see NEXT.md step 1.
18. **Held-out validation of v4 begins** (HELDOUT.md, pre-registered in 4333f71; glue and
    DeepSpeed check in 746fae6, before any run).
    - OpenRLHF df78645: pre R12/R13/R14 fail; post R13 clean while R12/R14 fail; later
      (c5bebd1) all 0.
    - So it is detected by A2/A3/A3on, and the post flags are explained by the later fix.
      A0/A1 miss. Exactly as predicted.
    - DeepSpeed 0.18.9's 1/gas and DP-mean were verified from source before the run.
    - Screening stopped at 5 included: df78645, slime #1372, verl #5417, TRL #4454 (not
      built, counted as a miss) and SkyRL #1296. prime-rl #4465 is excluded as
      precision-only and logged as a method blind spot.
19. **Held-out runs complete** (HELDOUT.md has the tables).
    - slime #1372 is caught by every arm through `ref`, 15/60, post 0. Calibration dropped
      R08, correctly: a zero-advantage group moves the batch whitening.
    - verl #5417: `scale` 60/60, a miss as predicted.
    - SkyRL #1296 is caught by A2+ (R12/R13/R14), post 0. Its pre counts equal df78645's:
      the same defect class, the same seeded trials.
    - **v4 survives the pre-registered kill rule.** Held-out A3 3/5.
20. **Shrinker validity flaw (post hoc).**
    - slime-1372's stored counterexample also fails at post. The shrinker's reward rounding
      produced equal rewards, and slime's float32 one-pass whitening then cancels.
    - Added `benchmark/shrink_validity.py`, which replays each A3 shrink and re-checks it
      on the fixed side, with optional differential shrinking.
    - 8/9 checked counterexamples are valid; transformers-ga was checked in two-process mode
      and is valid.
    - slime-1372's differential minimum is 3 live tokens / 4 positions, err 1.08e-5.
21. **slime whitening measured** (experiments/slime_whiten).
    - Results: NaN for near-equal inputs at spread/mean ≤ 3e-4, and NaN for every element
      of a constant 0.7 batch of ≥ 4096 tokens on CPU.
    - Known upstream as slime PR #2526 (open). Recorded as an addendum to findings/007, not
      as a new finding.

## 22. Live-bug hunt, verl multi-trajectory (2026-12-15): finding 008
**Target:** verl main `91b5caeb` (fetched 2026-12-15). The repo moved to `verl-project/verl`.

**Read:**
- `verl/trainer/ppo/v1/utils.py::compute_advantage_for_multi_trajectories`;
- the V1 `_compute_advantage` step order (`trainer_base.py:1769-1844`).

**Question:** each operation has a unit, a row (an output) or a session. What happens where
two operations with different units meet?

**Result:** finding 008.
- Sequence-level RS on a session's final output zeroes the other outputs' advantage. The
  advantage is read at `argmax` of the RS-modified mask.
- Reproduced with the real functions; numbers are in `experiments/verl_multitraj_rs/raw.txt`.
- Same at the heads of open PRs #8742, #8754, #8882 and #8984
  (`raw_open_prs.txt`; worktrees in `/home/user/fw_hist/verl-pr<n>`).

**Searches** (REST `search/issues`; the result lists below are from the session, unedited
apart from truncation to the top 5-6):
- "guard response_mask argmax multi-trajectory" (PRs) → Jackie2049/verl#7 (a fork PR, open,
  2026-07-14). Same argmax mechanism; no RS trigger, no sibling effect.
- "repo:verl-project/verl compute_advantage_for_multi_trajectories":
  - issues → #8741, #7956, #8651, #8777;
  - PRs → #8742, #8754, #9198, #8889, #8882, #8424.
- "repo:verl-project/verl multi-trajectory rejection" (PRs) → #9198, #8882, #8754, #8984,
  #8368, #8969.
- "rollout_rs session", "rejection sampling multi-turn", "rollout correction
  multi-trajectory", "final output rejected" (issues + PRs) → among others #1147, #7580,
  #8020, #8099, #8100, #8421, #8637, #8984.
- I grepped the bodies of #7580, #8100, #8637, #8024 and #8099 for
  reject/rollout_rs/argmax/rollout correction. Only #7580 ("invalid rejected", about
  weights) and #8637 (rejected tokens *within* the loss) match, and neither concerns this
  interaction.

**Method prior art found on the way (important):**
- **verl #8984** measures "moving the cut" of a linear session as a relative-L2 change of
  the full policy gradient. That is our accounting relation R15-R18, applied by a verl
  contributor.
- **verl #8637** adds minibatch-invariance tests over all registered policy losses. That is
  our layout relation R12.
- So the metamorphic-relation idea is being adopted upstream in verl, independently.
  Recorded in LEDGER.md B.

**Environment change:** installed ray, datasets, cachetools, torchdata, aiohttp, uvicorn,
fastapi and peft into `.venv` (verl import-time deps; no GPU code is run).

**Negative result kept:** none of the three open "session-level estimator" PRs would fix
this. Nothing else in the multi-trajectory advantage function looked wrong to me at this
depth. I did not audit `agent_loop_tq.py` or the padding path (#7449).


## 23. Duplicate re-check before drafting a verl issue (2026-12-16): 008 is now known upstream
**Why:** the project page said "upstream report in preparation". verl's contribution policy
requires a duplicate check close to filing, so I re-ran the searches before writing the
issue text.

**Search** (raw: `experiments/verl_multitraj_rs/raw_dupcheck_2026-12-16.txt`; 2026-12-16T15:54Z, REST `search/issues`, `repo:verl-project/verl`, each query
with `is:issue` and `is:pull-request`; the query needs one or the other or it returns 422):
- "compute_advantage_for_multi_trajectories", "argmax response_mask", "rollout_rs
  multi-trajectory", "rejection sampling session advantage", "multi_trajectories rollout
  correction".
- New since entry 22: **#8754 updated 2026-12-16, and it now matches "rollout_rs
  multi-trajectory".**
- Its PR body does not mention RS. The match was explained by fetching the head.

**What changed:**
- `git fetch origin pull/8754/head`: head `0d0c17b1`, dated 2026-12-16T02:30Z, "fix:
  preserve Pass@k config fallback and unmasked session scores".
- It sets `final_data.batch["response_mask"] = torch.ones_like(...)` before the estimator.
- Its comment describes exactly our trigger.
- New test `test_masked_final_session_score_is_broadcast_to_accepted_turns` (RLOO).

**Ran our reproducers at `0d0c17b1`** (`experiments/verl_multitraj_rs/raw_pr8754_fix.txt`):
- the sibling advantage is +0.866024, as in the control, where main gives +0.000000;
- sibling credit −1.117450e-01 = −4·0.866024/31 (hand check);
- the minimal snippet gives +0.707106 (main: +0.000000).

**verl main re-checked:** still `91b5caeb`; `utils.py:210` still has the argmax read-out.

**Result:**
- Finding 008 is a rediscovery. Our write-up (15 Dec, 16:34Z) predates the upstream fix
  commit, but it was unpublished and unreported.
- Upstream found it independently, and the fix is in an open PR.
- **Correction, 2026-12-17 (LOG entry E3 day):** the two bullets above have the order wrong.
  A CodeRabbit review comment on #8754 (2026-12-15T02:05:39Z, on head `87f3499d`) had
  already identified the trigger and the effect, about 14.5 h before our write-up. So
  upstream identified it first. See `findings/raw_coderabbit_timeline.txt`.
- **No issue will be drafted.** The page, README, findings index, NEXT and the review packet
  were corrected the same hour, before any outreach.

**Negative result kept:** the claim "no prior report found" held for about 10 hours.
