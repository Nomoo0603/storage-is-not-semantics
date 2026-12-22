# Review packet

## Session 2b, second milestone: finding 008 (verl V1 multi-output GRPO × rollout RS)
- **Repository:** `/home/user/unitprobe`. verl worktrees:
  - main: `/home/user/fw_hist/verl@91b5caeb4`;
  - pin: `/home/user/fw/verl` @6e278ed7;
  - open PRs: `/home/user/fw_hist/verl-pr{8742,8754,8882,8984}`.
- **Claim:** see `findings/008-verl-multitraj-rs-final-output.md`. In verl's V1 trainer, if
  sequence-level rollout rejection removes a session's final output, the session's other
  outputs get advantage exactly 0 and PG credit exactly 0. Rejecting an earlier output has
  no such effect.
- **Status (corrected 2026-12-17):**
  - **A rediscovery, second in time.** A CodeRabbit (automated reviewer) comment on open verl
    PR #8754 stated the same trigger and effect at 2026-12-15T02:05:39Z, on head `87f3499d`.
    That was about 14.5 h before our write-up (16:34Z), and on the head we reproduced at.
    The earlier text here said upstream found it "independently" after us. That was wrong
    about the order (`findings/raw_coderabbit_timeline.txt`).
  - Commit `0d0c17b1` of that PR (2026-12-16) fixes it, with an RLOO test. Our reproducer
    passes on it (`raw_pr8754_fix.txt`, LOG 23).
  - We found it by targeted, agent-assisted code reading, not with the automated harness.
  - Our added value is a GRPO gradient measurement with verl's real loss. No issue will be
    filed.
- **Prior art:**
  - Jackie2049/verl#7, a fork PR: same argmax mechanism, no RS trigger, its fix gives the
    same value as the bug;
  - verl #8741/#8742/#8754/#8882/#8984: same function, different defects; none fixed this
    at its 2026-12-15 head (#8754 does since `0d0c17b1`);
  - searches in LOG.md 22.
- **Assumptions:**
  - the combination is reachable: V1, multi-output agent loop, GRPO, decoupled RS,
    `rollout_log_probs` present. Shown by reading the code, not by a GPU run;
  - reading (a) or (b) of the objective, as stated in the finding.
- **Code paths:**
  - `verl/trainer/ppo/v1/utils.py:210-217`;
  - `trainer_base.py:1806-1823, 1837-1840`;
  - `rollout_corr_helper.py:411, 1108`;
  - `core_algos.py:329`.
- **Experiments / raw data:**
  - `experiments/verl_multitraj_rs/{repro.py,raw.txt,raw_pinned.txt,raw_open_prs.txt}`;
  - `tests/test_finding_008.py`.
- **Commands:**
  ```
  .venv/bin/python experiments/verl_multitraj_rs/repro.py /home/user/fw_hist/verl@91b5caeb4
  .venv/bin/python -m pytest -q tests/test_finding_008.py
  ```
- **Counterargument:** "dropping a session whose reward-bearing output is off-distribution is
  intended." But the code does not drop it:
  - the tokens stay in the denominator and keep their KL/entropy terms;
  - the reward stays in the group statistics;
  - the symmetric case behaves differently.
- **Falsification:**
  - a documented intent for exactly this asymmetry;
  - or a downstream session drop. Checked; there is none at the pin.
- **Recommendation:**
  - worth filing as a small issue, by you, after you read the 10-line mechanism (MATH §6b);
  - do not frame it as a headline;
  - frequency is unmeasured, and one GPU run with RS logging would measure it.

---

## Session 2b milestone: held-out validation of rules v4

**Repository:** `/home/user/unitprobe` (git, branch `master`). Framework checkouts:
`/home/user/fw/<name>`. Historical exports: `/home/user/fw_hist/<repo>@<sha12>`. A git
bundle is in `dist/unitprobe.bundle`.

**Claim:**
- Rules v4 (reference-calibrated relations) were frozen and pre-registered in commit
  `4333f71` before any held-out run. On 5 held-out real bugs (4 built) they gave **zero
  unexplained flags on fixed code**.
- A3 caught 3/5, A2 3/5, A0/A1 1/5.
- Every catch beyond the reference came from layout relations (R12/R13), on-policy, with
  3-token counterexamples that survive a validity check.
- One post-fix flag (OpenRLHF df78645 R12/R14) is a real remaining bug: a later upstream
  commit fixes it, and our run on that commit is clean. This was predicted before the run.

**Prior work:**
- Same as the session-2 packet below (polgrad, TTrace/nnTrace, TrainCheck, the HF/Unsloth
  GA-bug posts).
- The held-out bugs' own fix PRs are cited in HELDOUT.md.
- The slime whitening NaN is **slime PR #2526** (open). For 007 it is corroboration, not
  novelty.

**Assumptions:**
1. The intended objective of each held-out bug is the one in its module docstring, with
   its source. For df78645 it is the token mean over the global GA window. That is what
   OpenRLHF's later fix implements.
2. DeepSpeed 0.18.9 divides by GA steps and averages over DP. Verified from the sdist
   source: engine.py:2363-2365, 2485-2488, 2590, 3022-3026; sha256 in HELDOUT.md.
3. SkyRL #1296 was run with `use_kl_loss=False`. The KL-on default is untested
   (disclosed).
4. The emulated collectives (`_Dist`, record-then-replay) match the frameworks' all-reduce
   semantics.

**Code paths:**
- `benchmark/bugs/{openrlhf_df78645,slime_1372,verl_5417,skyrl_1296}.py`.
- `unitprobe/spec.py::_rpp_returns`, the only additive change.
- `benchmark/shrink_validity.py` (post hoc).
- `benchmark/aggregate.py` (held-out section).
- `experiments/slime_whiten/measure.py`.

**Experiments and raw data:**
- `benchmark/results/{openrlhf-df78645_{pre,post,later},slime-1372_{pre,post},verl-5417_{pre,post},skyrl-1296_{pre,post}}_v4.json`.
- `benchmark/results/shrink_validity.jsonl`.
- `experiments/slime_whiten/raw.txt`.
- Narrative: `benchmark/LOG.md` entries 16-21; HELDOUT.md (predictions written before
  each run, then results).

**Commands:**
```
cd /home/user/unitprobe
sha256sum unitprobe/difftest.py benchmark/common.py benchmark/run.py   # compare with HELDOUT.md
UNITPROBE_RULES=4 .venv/bin/python -m benchmark.run openrlhf_df78645 --side later
UNITPROBE_RULES=4 .venv/bin/python -m benchmark.run slime_1372          # also verl_5417, skyrl_1296
.venv/bin/python -m benchmark.shrink_validity slime_1372 --differential   # df78645: --fixed later
.venv/bin/python -m benchmark.aggregate --rules 3 --rules 4
.venv/bin/python experiments/slime_whiten/measure.py
```

**Strongest counterargument:**
- n = 4 built bugs.
- 2 of the 3 catches are one defect class, the per-micro-batch token mean, which is
  already folklore after the GA bug.
- So the held-out test mostly confirms "vary the micro-batch split", plus that calibration
  does not create false positives on 4 bugs.
- A3's extra axes (accounting, reward) were never needed on held-out bugs.

**What would falsify it:**
- A second frozen round in which v4 flags a fixed commit without a later fix to explain it.
- A held-out bug outside the GA/DP class that A3 catches and A2 does not. That would
  *support* the accounting axes; its absence in round 2 would weaken them further.

**Recommendation:**
- Do not publish yet.
- Either stop and keep this as a documented negative/modest result, or run a second frozen
  round of 3-5 bugs outside the aggregation class.
- For the finding you asked for, the live verl multi-trajectory paths are the better bet
  than more benchmark bugs (NEXT.md).

---

## Session 2 milestone: the historical-bug benchmark

**Repository:** `/home/user/unitprobe` (git, branch `master`). Framework checkouts:
`/home/user/fw/<name>`. Historical exports: `/home/user/fw_hist/<repo>@<sha12>`, plus
`tf-4.45.2` / `tf-4.46.0` for transformers. A git bundle is in `dist/unitprobe.bundle`.

**Claim** (all CPU, float64 except where the framework itself is float32):
- On 8 real, fixed gradient bugs, a reference-only check at the canonical layout (A0/A1)
  catches 2.
- Adding layout and accounting search axes (A3) catches 6, every one on-policy.
- Shrunk counterexamples are 2-4 response tokens.
- The method as pre-registered produced 4 false positives (FP #1-#3 on post-fix code, FP #4
  on a control), all from hand declarations. A retrospective repair (v4 calibration) removes
  FP #1-#3.

**Prior work** (LEDGER.md B):
- polgrad: off-policy conformance on ∂L/∂logπ; no layouts, no accounting unit, no bug
  corpus.
- TTrace/nnTrace: distributed vs single-device differential testing for Megatron.
- TrainCheck; the HF/Unsloth GA-bug posts (layout invariance as an oracle is standard after
  them).
- NeMo RL #4158/#5092 for finding 007.
- No corpus of fixed RL post-training gradient bugs was found.

**Assumptions:**
1. Each bug's intended objective is the one written in its module docstring, with its
   source. Three references were added post hoc and are marked.
2. Hybrid SUTs (the real changed function plus fixed glue, identical at both commits)
   preserve the bug's effect.
3. The DP/GA emulation in the glue mirrors the framework (each module cites the file:line
   it mirrors).
4. RTOL = 1e-5 relative to max |credit|.

**Code paths:**
- Method (frozen before any fix diff was read): `unitprobe/difftest.py`, `unitprobe/spec.py`,
  `tests/test_difftest.py`, BET.md.
- Benchmark: `benchmark/bugs/*.py` (one per bug), `benchmark/common.py` (declaration rules
  v1-v3, `calibrate` = v4), `benchmark/run.py`, `benchmark/controls.py`,
  `benchmark/aggregate.py`.
- Figure: `scripts/fig_benchmark.py` → `benchmark/benchmark.png`.

**Experiments and raw data:**
- `benchmark/results/<bug>_<side>_v<rules>.json` holds every trial count per arm and oracle,
  the first counterexample, the shrunk counterexample and the calibration report.
- Kept evidence: `*_v1.json`/`*_v2.json` (FP #1/#2), `*.json.keep` (FP #4; the transformers
  leaf artifact).
- Narrative: `benchmark/LOG.md`, entries 1-15 in order. Generated table:
  `benchmark/RESULTS.md`. Screening and deviations: `benchmark/SCREENING.md`.

**Commands:**
```
cd /home/user/unitprobe
.venv/bin/python -m pytest -q tests                                  # 29 tests
UNITPROBE_RULES=4 .venv/bin/python -m benchmark.run slime_2457       # any bug module; --side pre|post
UNITPROBE_RULES=4 .venv/bin/python -m benchmark.controls             # negative controls
.venv/bin/python -m benchmark.aggregate --rules 3 --rules 4          # RESULTS.md + summary.json
.venv/bin/python scripts/fig_benchmark.py --rules 4                  # the figure
.venv/bin/python experiments/nemo_std/measure.py                     # finding 007 table
```

**Strongest counterargument:**
- 8 bugs is small, and they were screened quick-to-build first. That selection favours
  self-contained loss code, which a function-level tester is good at.
- 3 of the 8 had their bug class known when the relations were written.
- v4 was written after reading all 8, so its zero-FP result is fitted, not validated.
- And "vary the micro-batch split" is folklore since the GA bug. The 6/8 vs 2/8 contrast may
  mostly restate that.

**What would falsify it:**
- A held-out set where A1 catches as much as A3 (K-B).
- Or where v4 still flags post-fix code (K-C for v4).
- Or a real bug that only an off-policy point catches, which would restore the off-policy
  framing.

**Recommendation:** do not publish anything yet. Validate v4 on 3-5 unread bugs (NEXT.md
step 1), then decide between a benchmark write-up and stopping.

---

## Session 1 packet (unchanged)


For someone checking this work in about 30 minutes. No expert feedback has been received yet;
nothing below claims otherwise.

## What is claimed
| claim | evidence | verify with |
|---|---|---|
| On-policy gradient tests cannot see the ratio unit (GSPO, OPSM) | proof in MATH.md §3 and the self-test | `.venv/bin/python -m pytest -q tests/test_harness.py` |
| slime computes GSPO's ratio and OPSM's KL per segment while weights are per rollout (baseline) | real functions + full-path cell | `.venv/bin/python repro.py` |
| miles does the same per sibling | real functions | `.venv/bin/python repro/miles_gspo_opsm_siblings.py` |
| SkyRL's step-wise KL loss is a mean over step rows | the real worker block | `.venv/bin/python repro/skyrl_kl_loss_stepwise.py` |
| slime silently drops rollouts when the global batch does not divide the rollout count | the real function | `.venv/bin/python repro/slime_dp_schedule_drop.py` |
| In a toy, a per-segment ratio costs 3-8% of final reward | pre-registered, 20 paired seeds | `.venv/bin/python experiments/toy_gspo_segments.py` (about 2.5 min) |
| The matrix (6 frameworks, 2,808 cells) | `results/*.json` | `.venv/bin/python -m unitprobe` |

## Reproducibility check done
A fresh `git clone` plus a fresh venv from `requirements.lock`, with the framework checkouts at
the pinned commits (`FW_DIR`), gives 26/26 tests passing. The first attempt used only
`requirements.txt` and failed 6 tests (tensordict and pandas missing; repros ignored `FW_DIR`).
Both are fixed. `scripts/setup.sh`'s clone step was not re-run from zero: the existing
checkouts were reused.

## What is explicitly NOT claimed
- Any effect on a real model's training (no level 4 or 5 evidence for a framework).
- Novelty of the class: SkyRL#1278 and yeto#602 predate it.
- That slime#2560 or verl#9130 were found first: they were found independently, after others.

## Threats to validity (please push on these)
1. **Adapter fidelity.**
   - DP and micro-batching are emulated around the real loss code, by summing what each rank
     back-propagates and dividing as the framework's all-reduce does. A wrong emulation would
     create or hide R12-R14 failures.
   - Mitigation: each adapter's docstring lists what is emulated. The pinned tests catch
     regressions. The positive controls (TRL bnpo, verl Dr.GRPO) match their documented or
     reported behaviour.
2. **AST extraction.** Code is extracted by marker strings. If upstream moves code, extraction
   fails loudly; it does not silently retype. The markers are in each adapter.
3. **Non-native split relations.**
   - verl, TRL and NeMo RL have no multi-row episode, so their R15-R18 cells only show what
     happens if you feed segments as samples.
   - They are faded in matrix.png and called informational in MATRIX.md.
4. **Tolerance.** The tolerance is 1e-5 relative. TRL's R11 fails at 4.5e-5 because of eps = 1e-4
   in the std. That is reported as an approximation, not a bug.
5. **The toy** is a tabular policy with Adam. Its effect sizes are not transferable. The
   mechanism (shorter averaging unit -> more clipping) is the part meant to transfer.

## Questions for a reviewer
- Is the segment, rather than the rollout, ever intended as GSPO's "sequence" in agentic RL?
  Is there a paper or design doc that argues for it?
- Which real metric would convince a maintainer: clip-fraction shift, reward, or KL drift?
- Is a coordinated slime and miles report better than two separate ones?
