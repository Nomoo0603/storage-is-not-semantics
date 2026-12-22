# Held-out validation of rules v4: pre-registration

Written and committed **before** any held-out SUT is run. Everything below the "Results"
heading is added afterwards, and nothing above it is edited after the first run. If it has
to be, the edit is a new dated paragraph that says what changed.

## Why
- Rules v4 (`benchmark/common.py::calibrate`) was written after all 8 built bugs had been
  read (`benchmark/SCREENING.md`, `LOG.md` entry 14). Its zero false positives on those 8
  are retrospective.
- This test asks one question: on bugs nobody read while writing v4, does v4 still give
  zero unexplained flags on post-fix code, and does the 6/8 detection rate hold up?

## Frozen artefacts (sha256 at the time of writing)
| file | sha256 |
|---|---|
| unitprobe/difftest.py | 371927f907528bf025cf3086392502d13b5f5ac491109f740e7f51528dd7db62 |
| benchmark/common.py | 956f09453b59bc0572f20546a246779dbeae3d7f230b5bff4df424f8678ee105 |
| benchmark/run.py | ce2d67b71512e92784790f73e70db36c285428c9f04c9a7149b952f900b18e55 |
| unitprobe/spec.py | d84beb8e7b3c81286bd1c3af0816918c445826f74192715d50b29d284ee25f27 |

- **`spec.py` may only grow.** A held-out bug whose objective spec.py cannot express gets a
  *new* named reference variant. It is added before that bug's SUT is run, in its own
  commit, and logged here. Existing variants are not edited.
- **Nothing else may change.** Arms, generator, oracles, tolerance (RTOL 1e-5), trial count
  (60, seed 0), declaration rules, calibration (300 trials, seed 1) and the counting rule
  stay fixed.
- **Per-bug glue** (`benchmark/bugs/<id>.py`) is new code by necessity. It is written from
  the framework's call path at the commit, never from the test outcome. Any change after a
  run is logged with its reason. A glue change that alters a result is reported as such.

## Selection (declared now)
- **Pool:** `benchmark/SCREENING.md`, "Listed, not screened".
- **Order:**
  - OpenRLHF df78645 first. It was screened after v4 was frozen, and its predictions are
    already written in NEXT.md.
  - Then round-robin over frameworks in the listed order: slime, verl, TRL, prime-rl,
    SkyRL, NeMo RL, OpenRLHF. Within a framework, candidates go in the listed order.
- **Criteria:** BET.md criteria 1-4, unchanged.
- **No reordering by ease.** This removes the deviation disclosed in SCREENING.md. A
  candidate that meets criteria 1-4 but cannot be built in the time box is counted as a miss
  for every arm.
- **Every candidate screened is logged below, with its reason.**
- **Stop rule:** 5 included bugs, or the end of this session's time box, whichever comes
  first. If fewer than 3 are included, the verdict is "insufficient", not "pass".

## Sides run per bug
- `pre`: parent of the fix.
- `post`: the fix commit.
- `later` (optional): a later upstream commit on the same code path. Used only under the
  kill rule's "explained" clause.

## Kill rule for v4 (declared now)
**v4 dies** if any `post` side shows a `fail` from a relation that v4 keeps, in any arm, on
any trial, unless the flag is *explained*. A flag is explained only if either:

- (a) **A later fix clears it.** A later upstream commit changes that code path, and the
  same harness at that commit (`later` side) gives 0 fails for that relation. The flag then
  counts as a detection of a genuine remaining bug.
- (b) **The real code causes it numerically.** A measured trace shows the flag comes from a
  numeric property of the real code, for example float32 rounding beyond RTOL, with file and
  line given (the standard set by findings/007). These flags are reported separately and
  count as neither a detection nor a false positive. More than one (b) explanation across
  the held-out set kills v4 anyway: a method that needs repeated rescue is not working.

A `post` flag that is neither (a) nor (b), including one caused by my declaration or by
spec.py, is a **false positive, and one is enough to kill v4.**

## What is reported (declared now)
- Per arm (A0, A1, A2, A3, A3on): held-out detections out of included bugs, under the
  existing counting rule (some oracle fails on ≥ 1 pre trial and 0 post trials). Where a
  `later` side is used, the `later` side replaces `post` in that rule.
- The shrunk counterexample size of each detection.
- Comparison with the built set (A3 6/8). If A3 catches fewer than half of the held-out
  bugs, say that the 6/8 does not generalise to an unscreened sample.

## Predictions

### OpenRLHF df78645 ("align token loss aggregation"), written before building
- **Objective** (stated by the fix and by #1249): a token-weighted mean over all response
  tokens in one optimizer step, across DP ranks and GA micro-batches.
- **pre (df78645^):** the actor loss is a `masked_mean` per micro-batch. Predicted: R12
  (GA split) fails, and R13 (DP split) fails. **Detected by A2/A3**, on-policy.
- **post (df78645):** the token count is the micro-batch's mask all-reduced over DP only.
  Predicted: R13 passes. R12 fails **if** DeepSpeed divides the loss by the GA step count;
  this is not yet verified from source, and the check is recorded below before the run.
- **later (c5bebd1, OpenRLHF #1249, "Normalize token-level loss over the global
  gradient-accumulation batch"):** predicted clean, all 0.
- **If post fails R12 and later is clean,** the flag is explained under (a): a genuine
  remaining bug that the fix half-closed. If later still fails R12, it is a v4 false
  positive or a live bug. Which one gets decided by reading HEAD, and it is reported either
  way.

### df78645: DeepSpeed check and sharpened predictions (added before any held-out run)
- **Verified from source, deepspeed==0.18.9** (OpenRLHF's pin, requirements.txt @df78645;
  sdist sha256 `ee4818dcf342794f74f429a0aeebef90291ec808fa82609c5140c23e665c4011`):
  - `engine.backward(loss)` defaults to `scale_wrt_gas=True` (runtime/engine.py:2590).
  - Backward hooks on the engine's forward outputs divide the incoming gradient by
    `gradient_accumulation_steps()` (engine.py:2363-2365, 2485-2488).
  - The DP all-reduce averages (engine.py:3022-3026).
  - OpenRLHF calls `model.backward(loss)` with no arguments
    (utils/deepspeed/deepspeed.py:177-181 @df78645).
  - So the "if" in the post prediction above holds.
- **Glue:** `benchmark/bugs/openrlhf_df78645.py`. DP collectives are emulated by
  record-then-replay, so the real `get_loss_batch_info` and `iter_grad_accum_global_norm`
  decide what is counted. Layouts whose DP shards would get different gas are N/A.
- **Sharpened predictions:**
  - pre: R12, R13 and R14 fail. A0 and A1 miss, because at the canonical layout (dp 1,
    one micro-batch) the pre code is an exact token mean.
  - post: R13 passes. R12 and R14 fail whenever micro-batches have unequal token counts.
  - later (c5bebd1): R12, R13 and R14 all pass; every kept relation gives 0.
  - So the expected verdict is: detected by A2, A3 and A3on; the post R12/R14 flags are
    explained under (a); no v4 false positive.

### Predictions for the other included bugs (written before building them)
- **slime #1372.** Config: `reinforce_plus_plus`, kl_coef > 0, k1, gamma 1, with
  `--normalize-advantages`, which slime requires for this estimator (arguments.py:1542 @16644191).
  - pre: the returns include −β·KL at tool tokens, which affects every earlier live token.
    `ref` fails on trials with interior tool tokens. R05 (insert masked tool tokens) fails.
    Predicted detection by A0 (ref) on tool-token trials, and by A2.
  - post: clean.
- **verl #5417.** Config as verl-5366: loss_scale_factor C = 16, a constant. C = None
  raises at pre (core_algos.py @b8d91ef8^), so C = 16 is the only config valid at both
  sides.
  - pre: the gradient is B times the intended one, B = global batch size. That is a pure
    positive rescaling within a step: `ref` gives `scale`, and R06 and R08 are
    "proportional", which accepts any k > 0.
  - **Predicted miss for every arm.** post: clean.
- **SkyRL #1296.**
  - pre (`token_mean`, i.e. the pre-fix default): R12 fails, plus R13 if the DP reduction
    is a per-rank mean. A0 and A1 miss, because the canonical layout is one micro-batch.
  - post: clean. Details are refined before the run, after the glue is read from the code.

### SkyRL #1296: config fixed before the 60-trial run
Written after reading worker.py/trainer.py at both commits and after a 6-trial smoke test
(seed 7). The smoke test agreed with the screening-time prediction above.

- **Config:** policy_loss_type "regular", loss_reduction "token_mean", eps 0.2/0.2,
  **use_kl_loss False**, no entropy loss.
- **Why KL off:**
  - The fix's stated scope is the policy-loss `token_mean`.
  - The KL term (`masked_mean(kl, mask, dim=-1).mean()`, a per-sequence mean) only had its
    micro-batch weighting changed here, and #2340 (9876c002) changed it again.
  - **The KL-on default is therefore untested, and that is disclosed as a gap**, not run
    and hidden.
- **Glue:** some glue differs by side, because the fix changes those worker.py lines
  (pre: grad × 1/#micro-batches; post: loss × dp_size). It is transcribed with line numbers
  in `benchmark/bugs/skyrl_1296.py`.
- **Predictions:** pre: R12, R13 and R14 fail; A0 and A1 miss. post: 0 everywhere.

### slime #1372: config fixed and prediction corrected before the 60-trial run
- **Config:**
  - `reinforce_plus_plus` with `--normalize-advantages`, `--kl-coef 0.01`, k1, gamma 1.0,
    cp_size 1, `--calculate-per-token-loss`.
  - kl-coef 0.01 is my choice: the default 0.0 removes the KL term and with it the bug, and
    slime documents no value.
- **spec.py growth:** new `adv="rpp_returns"` (additive only; the 29 tests still pass).
  Checked by hand on a 4-token example with an interior masked token (returns
  [0.992, 0.993, 0.993, 0.996]).
- **Domain:** slime asserts that no sequence is fully masked, so such batches (R03) are N/A
  at both sides.
- **Correction to the screening-time prediction.** "R05 fails" was **wrong**. R05 inserts
  tool tokens with `logp_old = logp_ref = -2`, so their KL is 0 and the bug cannot change
  them.
  - Found by a probe (`make_batch(seed=3, tool_frac=0.3)`) before the run. That probe gave
    pre `ref` fail, err 1.7e-3; post `ref` pass, err 4.9e-7 (float32); R05 pass at both
    sides.
- **Corrected prediction:**
  - pre: `ref` fails on trials with interior loss-masked tokens (tool_frac 0.3 trials).
    **Detected by A0 and every later arm.** R05 does not fail.
  - post: `ref` passes, with float32 error around 1e-7, far below RTOL; every kept relation
    gives 0.

## Screening log
| order | candidate | decision | reason |
|---|---|---|---|
| 1 | OpenRLHF df78645 | include | gradient path (actor loss aggregation); objective stated by fix + #1249; CPU-extractable |
| 2 | slime #1372 (16644191) | include | `get_reinforce_plus_plus_returns`: per-token KL reward computed on loss-masked (tool) tokens too. On the advantage path; objective (KL only on model tokens) stated by the fix title; CPU-runnable at cp_size 1. Needs a new spec.py variant (REINFORCE++ per-token returns). |
| 3 | verl #5417 (b8d91ef8) | include | `agg_loss` "seq-mean-token-sum-norm" lacks the seq-mean (1/B). Same function and glue as verl-5366. Objective stated by the PR ("fixes the seq-mean semantics"). |
| 4 | TRL #4454 (941fb332) | include, **not built: counted as a miss for every arm** | GFPO filtering leaves `old_per_token_logps`/`ref_per_token_logps` unfiltered, misaligned with kept completions. The changed code sits inside `_generate_and_score_completions`, which also generates. A hybrid SUT would need the real generation method, a tiny model and reward functions on CPU; extracting only the filtering lines would mean writing the bug myself. |
| 5 | prime-rl #4465 (c902e52d6) | exclude (criterion 1) | A precision-only fix: a positive constant moves from before backward to after it to avoid MXFP8 underflow. The PR: "gradients agree with main up to expected bf16 rounding differences". The exact-arithmetic gradient is unchanged. **Logged as a blind spot of the float64 method (precision bugs), not as a silent exclusion.** |
| 6 | SkyRL #1296 (bf243b8d) | include | `token_mean` averaged per micro-batch instead of over the mini-batch (GA class). Objective stated by the PR. |

The stop rule is reached at 5 included (rows 1, 2, 3, 4, 6). The remaining listed candidates were not screened.

## Results

### 1. OpenRLHF df78645 (run 2026-12-15, rules v4, 60 trials, seed 0)
Command: `UNITPROBE_RULES=4 python -m benchmark.run openrlhf_df78645 --side {pre,post,later}`.
Raw output: `benchmark/results/openrlhf-df78645_{pre,post,later}_v4.json`.

| side | commit | A0 | A1 | A2 | A3 | A3on | failing oracles (trials) |
|---|---|---|---|---|---|---|---|
| pre | cb621dbb90 | 0 | 0 | 53 | 53 | 53 | R12 46, R13 48, R14 34 (19 N/A) |
| post | df78645ec8 | 0 | 0 | 46 | 46 | 46 | R12 46, R14 25 (19 N/A); **R13 0** |
| later | c5bebd1438 | 0 | 0 | 0 | 0 | 0 | none (R14 19 N/A) |

- **Calibration** (identical at every side, since it never calls the SUT): R07 is dropped,
  because the reference itself fails it at adv_eps 1e-6 (err 1.19e-5); this is the FP #3
  class. R01-R06, R08, R10 and R12-R14 are kept.
- **Every prediction held:** pre R12/R13/R14; post R13 passes while R12/R14 fail; later
  clean; A0 and A1 miss.
- **Post flags are explained under clause (a).** c5bebd1 changes that code path
  (`iter_grad_accum_global_norm`), and the `later` side gives 0 R12/R14 fails. They count
  as detections of the genuine remaining GA bug, not as v4 false positives.
- **Detection:** A2, A3 and A3on detect. R13 detects even under the strict rule (0 on
  post); R12 detects with `later` replacing `post`.
- **Shrunk counterexample** (R12): 1 group, 2 episodes, all-live rows of lengths 1 and 2
  (3 tokens), err 0.50. The micro-batch token means weight the 1-token row twice as much
  as a token mean does.
- R14 is N/A on 19/60 trials (the domain rule: unequal gas across DP shards).

### 3. verl #5417 (rules v4, 60 trials, seed 0)
Command: `UNITPROBE_RULES=4 python -m benchmark.run verl_5417`.
Raw output: `benchmark/results/verl-5417_{pre,post}_v4.json`.

| side | commit | A0-A3on detections | ref `scale` | relation fails |
|---|---|---|---|---|
| pre | 03396b02bc | 0 in every arm | 60/60 in every arm | none |
| post | b8d91ef8d9 | 0 | 0 | none |

- **Calibration:** R07 dropped, as for df78645. Kept: R01, R02, R04-R06, R08, R10,
  R12-R14.
- **As predicted: a miss for every arm.** The pre-fix gradient is a pure positive
  rescaling (×B), which the frozen method records as `scale`, not as a detection.
- **No post flag.**
- **The "pure rescaling" class now has 3 bugs:** verl-5366 (built set, missed), TRL #6024
  (qualifying, not built) and verl #5417 (held-out, missed). It is the method's largest
  blind spot.


### 5. SkyRL #1296 (rules v4, 60 trials, seed 0)
Command: `UNITPROBE_RULES=4 python -m benchmark.run skyrl_1296`.
Raw output: `benchmark/results/skyrl-1296_{pre,post}_v4.json`.

| side | commit | A0 | A1 | A2 | A3 | A3on | failing oracles (trials) |
|---|---|---|---|---|---|---|---|
| pre | 49427ac934 | 0 | 0 | 53 | 53 | 53 | R12 46, R13 48, R14 34 (19 N/A) |
| post | bf243b8d64 | 0 | 0 | 0 | 0 | 0 | none (R14 19 N/A) |

- **As predicted:** detected by A2/A3/A3on; A0 and A1 miss; post clean, so no v4 false
  positive.
- **Shrunk counterexample** (R12): 2 episodes, all-live rows of lengths 1 and 2, err 0.50.
  Calibration drops only R07, as for the other held-out bugs.
- **Not independent of df78645.** The pre-side counts equal df78645's exactly. That is
  expected: both bugs are "mean of per-micro-batch token means", evaluated on the same
  seeded trials. It is a consistency check between two independently written glues, but
  these two held-out catches are **one defect class in two frameworks**, not two
  independent tests of the method.

### 2. slime #1372 (rules v4, 60 trials, seed 0)
Command: `UNITPROBE_RULES=4 python -m benchmark.run slime_1372`.
Raw output: `benchmark/results/slime-1372_{pre,post}_v4.json`.

| side | commit | A0 | A1 | A2 | A3 | A3on | failing oracles (trials) |
|---|---|---|---|---|---|---|---|
| pre | 60bfe04fee | 15 | 15 | 15 | 15 | 15 | ref 15; R03 N/A 60 (slime's own domain) |
| post | 166441911f | 0 | 0 | 0 | 0 | 0 | none |

- **Calibration** dropped R08 (err 0.46): a zero-advantage group shifts the batch whitening
  statistics, so it is not inert under this objective. Calibration did what it is for. R07
  and R09-R11 were never claimed for `rpp_returns`.
- **As corrected-predicted:** detected by A0 and every later arm, through `ref`, on trials
  with interior tool tokens. R05 never fails. Post is clean.
- **Shrinker drift (post hoc finding, see "Shrink validity" below).** The stored A3
  counterexample (2 one-token episodes, rewards 1.0/1.0, err 0.26) **fails at post too**,
  so it is not a counterexample of #1372.
  - **Cause:** the shrinker's reward-rounding step made the rewards equal. The whitened
    returns then differ only by β·KL (spread/mean around 1e-3), and slime's float32 one-pass
    variance cancels. That is the findings/007 mechanism, here in slime.
  - **The trial-level detection is unaffected:** the original trial 3 fails at pre (err
    2.6e-3) and passes at post.
  - **Differential shrink** (accept only "pre fails and post passes"): 2 episodes, rows of
    3 and 1 positions, mask [1,1,0] and [1], 3 live tokens and 4 positions, pre err 1.08e-5.
    That is just above RTOL, so the minimal case sits at the tolerance edge.

## Shrink validity (POST HOC, all detected bugs)
Tool: `benchmark/shrink_validity.py`. It replays the A3 first detection and shrink exactly,
confirms the replay matches the stored counterexample, then re-checks the shrunk batch on
the fixed side. Raw output: `benchmark/results/shrink_validity.jsonl`.

| bug | oracle | shrunk tokens | replay = stored | pre | fixed side | valid? |
|---|---|---|---|---|---|---|
| skyrl-1353 | ref | 2 | yes | fail 1.0 | pass | yes |
| openrlhf-gspo | ref | 3 | yes | fail 0.33 | pass | yes |
| prime-2562 | R13 | 3 | yes | fail 0.50 | pass | yes |
| slime-2457 | R15 | 3 | yes | fail 0.63 | pass | yes |
| skyrl-1507 | R15 | 4 | yes | fail 1.0 | pass | yes |
| transformers-ga | R12 | 3 | yes (two-process mode) | fail 0.50 | pass | yes |
| openrlhf-df78645 (held-out) | R12 | 3 | yes | fail 0.50 | pass (later) | yes |
| skyrl-1296 (held-out) | R12 | 3 | yes | fail 0.50 | pass | yes |
| slime-1372 (held-out) | ref | 2 | yes | fail 0.26 | **fail 0.26** | **no**; the differential shrink gives 3 live / 4 positions |

The frozen shrinker keeps "this oracle still fails", not "this bug still shows". When the SUT
holds a second defect, it can walk onto that defect. That happened in 1 of the 9 checked
cases. Reported counterexample sizes should come from a differential shrink wherever a fixed
side exists. In blind use, where none exists, a shrunk counterexample must be re-validated
against the original failure's signature before it is reported.

## Verdict (against the rules declared above)

**Held-out detections**, with 5 included and 4 built. TRL #4454 counts as a miss for every
arm. For df78645, `later` replaces `post` as pre-registered.

| bug | A0 | A1 | A2 | A3 | A3on | detecting oracle | valid shrunk size |
|---|---|---|---|---|---|---|---|
| openrlhf-df78645 | miss | miss | **caught** | **caught** | **caught** | R12 (R13 also; R13 is 0 on post) | 3 tok |
| slime-1372 | **caught** | **caught** | **caught** | **caught** | **caught** | ref | 3 live tok (differential) |
| verl-5417 | miss (scale) | miss (scale) | miss (scale) | miss (scale) | miss (scale) | none; pure rescaling | n/a |
| TRL-4454 | miss | miss | miss | miss | miss | not built | n/a |
| skyrl-1296 | miss | miss | **caught** | **caught** | **caught** | R12 | 3 tok |
| **total** | **1/5** | **1/5** | **3/5** | **3/5** | **3/5** | | |

**Kill rule: v4 survives.**
- The only `post` flags were df78645's R12/R14. They are explained under clause (a):
  c5bebd1 changes that code path, and its `later` run gives 0.
- No clause (b) explanation was needed on any post-side trial.
- No other kept relation fired on any post side.

**Generalisation bar: not triggered.** A3 caught 3/5 (60%), against 6/8 (75%) on the built
set; the bar was "fewer than half".

**What this does and does not show** (hostile-reviewer reading):
1. **n is small:** 5 included, 4 built. One more false positive would have killed v4.
2. **The A3 catches are less independent than 3/5 suggests.** df78645 and skyrl-1296 are
   the same defect, "mean of per-micro-batch token means". Their pre-side oracle counts are
   identical, and they share a class with transformers-ga in the built set. The held-out
   evidence for layout relations is one class seen twice.
3. **On held-out bugs A3 = A2.** Every catch beyond A1 came from layout relations
   (R12/R13). The accounting (R15-R18) and group/reward (R06-R11) relations added nothing
   here.
4. **Off-policy points contributed nothing again.** Every first detection was at σ = 0,
   consistent with K-D.
5. **The scale-blind gap now has 3 bugs:** verl-5366, TRL #6024 and verl #5417. It is the
   largest known gap.
6. **v4's known blind spot was not exercised.** FP #4 was an objective feature that
   spec.py does not model; none of these 4 bugs had one. Passing here does not show that
   blind spot is closed.
7. **The shrinker can report a counterexample of the wrong defect** (slime-1372). The 2-4
   token sizes reported for the built set all survive the check (table above).
8. **A second, real defect surfaced as a by-product:** slime's float32 one-pass whitening
   (findings/007 addendum). It is **known upstream**: slime PR #2526, open, unmerged at
   8ec3d9ed (2026-12-04). It never fired on the 60 post trials; it was reached only by the
   shrinker's equal-reward batches.

**Bottom line:** rules v4 moves from "retrospective" to "passed one small, pre-registered
held-out test". It is not validated in general. The claim it supports is: on real RL-loss
bugs, layout relations catch the gradient-accumulation/DP aggregation class on-policy with
3-token counterexamples. A reference check on one canonical layout catches only semantic
bugs (slime-1372). Pure rescalings are invisible to the method.
