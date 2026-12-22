# Storage is not semantics

**What we found.** Storing one GSPO episode as one row per turn silently switches GSPO's
sequence ratio from the episode to the turn, and on GPT-2 this adds a systematic term to each
update's gradient that no batch size averages away: it equals the gradient's own sampling noise
at 59 groups of 8 episodes [95% CI 50, 74] (preregistered; two independent rollout pools predict
each other). In short paired online runs the term decorrelates across steps, so its expected
horizon to match the summed noise is 69 steps [95% CI 31, ∞), at least about 4× the fixed-policy
7.4, and an earlier exploratory 15–26-step horizon, which failed its preregistered test, stays
withdrawn. An exact correction, one per-episode statistic rebuilt from episode ids, removes the
term in real arithmetic; it ships as an opt-in verl patch with 127 tests, run end to end in our
own trainer but not inside verl.

GPT-2 124M on a toy multi-turn game: mechanism evidence, not a training-outcome result.
[Technical note](NOTE.md) · [paper (PDF)](paper/main.pdf) · [E8 online results](experiments/e8_online/RESULTS.md) ·
`python reproduce.py` re-runs the mechanism checks and tests and recomputes every E7/E8
analysis from committed files.

Status: research note by Noah Lkhagvajav, not peer-reviewed. Nothing here has been submitted,
and no upstream PR has been opened. The public copy,
[storage-is-not-semantics](https://github.com/Nomoo0603/storage-is-not-semantics), holds these files without the git history
([RELEASE.md](RELEASE.md)).

## The question
**When does the way an agent trajectory is *stored* become an unintended optimisation
hyperparameter in RL post-training?**

Frameworks often store one agent episode as several training rows: one per turn, per
compaction segment, or per length chunk. This repository asks when that changes the
policy gradient, and what to do about it.
- Every comparison is made on exact per-token credit ∂L/∂log π or on parameter
  gradients, never on scalar losses.
- Framework code is run at pinned commits.

**Main result (E7, preregistered; [NOTE.md](NOTE.md)).** Storing GSPO episodes as turn rows
adds a *systematic* part to the gradient that no batch size averages away. In two independent
pools of 2048 sampled GPT-2 episodes it equals the gradient's own sampling noise at
n\* = 59 groups of 8 [95% CI 50, 74], and each pool's estimates predict the other's
disjoint-batch measurements (1/21 and 0/21 checks fail). Segment lengths, not where the cuts
fall, explain it. One fixed policy on a toy task: a mechanism result, not a training outcome.

**Online (E8, preregistered; [results](experiments/e8_online/RESULTS.md)).** Along a short
training run, the per-step discrepancy is about as large as at fixed θ, but it decorrelates
across steps: the inner product of consecutive steps' discrepancies is 0.80 ± 0.14 (0.65 of E7's
‖b‖² = 1.24), of steps 16 apart −0.10 ± 0.14, and the mean over all pairs is 0.16 ± 0.10. The systematic part still persists,
marginally (z = 1.68 against a threshold of 1.645; approximate interval). Summed over 8-group
steps, its expected horizon to reach the summed noise is T\* = 69 steps [95% CI 31, ∞), at least
about 4× E7's 7.4 at the lower limit. In the one observed trajectory the summed discrepancy
exceeded the summed noise from step 15 to step 29 and at 31 (one noisy path, not a test; it
includes the per-step variance). So n\* = 59 describes a single
update; over training with small steps the term accumulates more slowly.

## What we found (with evidence levels)
| | result | evidence |
|---|---|---|
| **When storage matters** | Four kinds of dependence, sorted by the fix each needs: (i) structural per-row weights (known; verl #7580); (ii) detached per-row value weights such as sequence-level rollout IS/RS (fix: compute per episode); (iii) differentiable dependence inside a clip, i.e. GSPO's sequence ratio (needs a cross-row statistic); (iv) advantage-level. Only (iii) is invisible when π_θ = π_old bitwise | proof (elementary); [THEORY.md](THEORY.md) |
| **Exact fix for (iii)** | One detached (Σδ, n) per episode, combined by scatter-add/all-reduce. Equivalently, a detached per-row shift of the old log-probs, which needs no loss-code change | proof + [minimal_repro.py](minimal_repro.py) |
| **verl patch** | Opt-in `gspo_ratio_unit: episode`, plus an episode-id producer written at advantage time. Guards refuse what it does not cover. 127 tests against verl's real code (loss, PPO loss entry point, id producer). **Not run end to end inside verl**: the worker fetch is not traced, and mini-/micro-batch splits can separate an episode's rows (the option then raises). Our own trainer runs the correction end to end (E8) | framework reproduction; [correction/](correction/README.md) |
| **Does it change learning? (toy)** | E1's 7.7% gap at fixed hyperparameters vanishes in final reward once lr is tuned. A reliable −0.4% AUC slowdown remains after tuning. Matching clip rates closes ~88% of the fixed-ε gap, with a reliable residual. The toy's trust region is never useful, so it cannot speak to where clipping matters | synthetic demonstration; [EXPERIMENTS.md](EXPERIMENTS.md) E3 |
| **Does the turn-vs-episode discrepancy average out with batch size? (E7)** | No. Preregistered; two independent pools of 256 GRPO groups (2048 sampled episodes each) at a fixed policy with a realistic clip rate (0.21 / 0.19). Splitting Δ_B = g_turn − g_episode into a systematic part b and a part that shrinks like 1/n: b ≠ 0 in both pools (z 7.4, 6.9); it equals the sampling noise at n\* = 59 [50, 74] groups pooled. The inner product of the discrepancies on disjoint batches stays at 1.1–1.3 from n = 2 to 256 while the noise falls from 37 to 0.19. Cross-pool prediction validated (1/21, 0/21 checks fail). A length-matched random partition gives nearly the same b (difference 7% of ‖b‖²). Along the episode gradient μ, the turn-row gradient's component is about 32% larger (κ = 0.32; that component is 45% of ‖b‖²); the orthogonal 55% alone reaches the noise at 108 [87, 144] groups (exploratory). **E4's 15–26-step horizon fails** (T_c(8) = 6.0 [5.0, 7.7]) and is withdrawn | real-model mechanism evidence, fixed θ, one task; [NOTE.md](NOTE.md), [protocol](experiments/e7_batch_scaling/PROTOCOL.md), [verdicts](experiments/e7_batch_scaling/runs/PROTOCOL_VERDICTS.md) ("Not run (yet)" there means not in the committed runs; see the protocol's deviation log) |
| **Real model (GPT-2 124M, real sampled multi-turn trajectories)** | Preregistered fixed-data replay of three GSPO steps on two datasets of 256 sampled game episodes, at two learning rates. Storing turns as rows changes the minibatch gradient by 34–85% of its minibatch sampling noise at all 12 points (*sub-noise*; 36% and 56% at the only two of the 12 points with a realistic clip rate). Turn cuts give 1.08–1.61× the difference of random cuts with the same count. verl's own GSPO function on the same arrays: the correction makes the per-token credit difference exactly 0 at all 32 points (float64 arrays); parameter gradients agree to fp32 precision (D ≤ 1.6e-6), not bitwise. By the preregistered coherence rule the per-step differences are partly aligned across minibatches, so they *could* accumulate (exploratory: after ~15–26 steps at the in-band points); that rule is weak (three pairs, negative baseline). E7 tested the horizon directly and it fails (6.0 [5.0, 7.7] steps at fixed θ), so the 15–26 figure is withdrawn. The game's stop rule makes the action mostly a single number, so this is weak as an *agent* task | real-model evidence, one rollout batch per dataset, no training run; [EXPERIMENTS.md](EXPERIMENTS.md) E4, [results](experiments/e4_gpt2_replay/results/E4_RESULTS.md) |
| **Real model (Qwen2.5-0.5B-Instruct, bf16 sampler, fp32 trainer)** | Preregistered fixed-data replay of three GSPO steps on 128 sampled game episodes (success 0.52). Storing turns as rows changes the minibatch gradient by 53–63% of its minibatch sampling noise at k = 3 (*sub-noise* by the preregistered rule; no tested point is material or negligible). Every preregistered point zeroes 42–79% of tokens under the episode unit, far above production GSPO. One exploratory point at a realistic clip rate (25%) gives 64%. Over all nine points the ratio is 34–92%, while drift varies ~170×. The behaviour screen shows no consistent direction. One gate bound was amended before results (fp32 floor; disclosed) | real-model evidence, one rollout batch, no training run; [EXPERIMENTS.md](EXPERIMENTS.md) E6, [results](experiments/e6_qwen_replay/results/E6_RESULTS.md) |
| **Do we need a test harness?** | No. On 12 historical framework bugs, the harness's own relations run on one fixed batch catch 7/12, and a reference check adds 3 more (10/12), against 9/12 for the full harness. Real polgrad 0.2.1 catches 2/12 (2/2 in its scope). Move-the-cut sees GSPO's ratio unit only off-policy | framework reproduction; [EXPERIMENTS.md](EXPERIMENTS.md) T1 |
| **What is not new** | The qualitative observation (SkyRL #1278), the structural part and its fix (verl #7580, outcome–mass alignment), the move-the-cut test (verl #8984) | [NOVELTY.md](NOVELTY.md) |
| **Online, paired runs (E8)** | Preregistered; three arms from the same start and seeds (episode 32 iterations, turn 16, turn + correction 3). In the episode arm the discrepancy's alignment across steps is U_Δ = 0.16 ± 0.10 (z 1.68: persists, marginally; approximate interval), against ‖b‖² = 1.24 at fixed θ. Horizon T\* = 69 steps [31, ∞) vs E7's 7.4 [6.2, 9.2]. E4's 15–26 is not excluded online (T_cross 53.5 [24, ∞)) but stays withdrawn by the preregistered rule. Turn arm: no persistent part over 16 iterations (z −0.10); over the same 16 iterations the episode arm gives z 1.40, so the arms cannot be told apart. The correction run reproduces the episode credit to 7e-7 and verl's statistic to 1e-10; rollouts diverge after the first update at rounding level | one short trajectory per arm, toy task; [results](experiments/e8_online/RESULTS.md) |
| **Not shown** | Any effect on real LLM training outcomes or final task performance. E8 runs 3–32 iterations per arm of a toy task and makes no performance claim | [paper/](paper/) limitations |

An adversarial review of this work, and what changed because of it:
[reviews/ADVERSARIAL_REVIEW_1.md](reviews/ADVERSARIAL_REVIEW_1.md),
[RESEARCH_LOG.md](RESEARCH_LOG.md).

## Where to read
- [paper/main.tex](paper/main.tex): the paper.
- [THEORY.md](THEORY.md): propositions with proof status; what is elementary and what may
  not be.
- [EXPERIMENTS.md](EXPERIMENTS.md): every experiment, labelled with its evidence level,
  protocol and raw outputs.
- [NOVELTY.md](NOVELTY.md): prior-art ledger.
- [RESEARCH_LOG.md](RESEARCH_LOG.md): what was tried, in order, including withdrawn
  claims.
- [RELEASE.md](RELEASE.md): how the public copy is made, and what it leaves out.
- [correction/](correction/README.md): the verl patch, its tests and its stated limits.
- [findings/](findings/README.md): earlier framework findings, each with the stated
  objective, pinned commit/file/line, command and raw output.
  - Finding 008 is a rediscovery: an automated reviewer had flagged it about 14.5 h
    earlier.

## History: the test harness (kept as a negative result)
This project started as `unitprobe`, a randomised metamorphic test harness for RL
libraries. Its benchmark and held-out results are below. T1 (above) shows that the
harness's machinery added no detection over the same relations run on one fixed batch.
The harness code remains here for reproducibility, but it is not the recommended
artifact.

The [project page](https://unitprobe.vercel.app) is built from `site/` by `site/build.py`,
which reads every number from committed analysis files. It is deployed from `main`.

### Benchmark: which test axes catch real, fixed bugs?
![benchmark](benchmark/benchmark.png)

8 real gradient bugs from slime, SkyRL, prime-rl, OpenRLHF, transformers and verl. Each runs
the **same** test code at the pre-fix and the post-fix commit, on the real changed function
plus fixed glue. Five search arms differ only in which axes they may vary:
- A0: on-policy reference;
- A1: off-policy reference, polgrad-style;
- A2: + execution layout;
- A3: + accounting unit and reward relations;
- A3on: A3 restricted to on-policy points.

Results and kill criteria: [benchmark/RESULTS.md](benchmark/RESULTS.md); the narrative,
including 4 false positives and their causes: [benchmark/LOG.md](benchmark/LOG.md); screening
and deviations: [benchmark/SCREENING.md](benchmark/SCREENING.md).

**Held-out test (pre-registered, [benchmark/HELDOUT.md](benchmark/HELDOUT.md)).**
- Rules v4 were frozen and then run on 5 bugs nobody had read (4 built): OpenRLHF df78645,
  slime #1372, verl #5417 and SkyRL #1296; TRL #4454 is not built and counts as a miss.
- Result: A3 3/5, A0/A1 1/5, and no unexplained flag on fixed code.
- The small n, the one shared defect class and the pure-rescaling gap are spelled out
  there.
```
UNITPROBE_RULES=4 .venv/bin/python -m benchmark.run <bug_module>   # e.g. slime_2457; --side pre|post|later
.venv/bin/python -m benchmark.shrink_validity <bug_module> [--differential] # is the shrunk case still a pre/fixed difference?
.venv/bin/python -m benchmark.aggregate --rules 3 --rules 4
.venv/bin/python scripts/fig_benchmark.py --rules 4
```

### Quick start (harness)
```
./scripts/setup.sh                       # clones frameworks at the commits in frameworks.lock, makes .venv
.venv/bin/python -m pytest -q tests      # 29 tests: harness self-tests, pinned framework cells, repros
.venv/bin/python repro.py                # the baseline result on slime's real code
.venv/bin/python -m unitprobe            # full matrix -> results/<adapter>.json (one subprocess per adapter)
.venv/bin/python scripts/gen_docs.py && .venv/bin/python scripts/make_matrix_png.py   # MATRIX.md, matrix.png
```

### Layout (harness)
| path | what |
|---|---|
| `unitprobe/batch.py` | framework-neutral batch, exact per-token credit probe, probe points |
| `unitprobe/relations.py` | relation registry R01-R18, each with the objective that makes it an invariance |
| `unitprobe/runner.py` | matrix runner and comparators (equal, proportional; tolerance 1e-5 relative) |
| `unitprobe/loader.py` | loud stubs, AST extraction of real framework code (never retyped) |
| `unitprobe/adapters/` | slime, verl, TRL, SkyRL, prime-rl, NeMo RL. Every emulated piece is listed in each module docstring and `STUBS` |
| `MATRIX.md`, `matrix.png` | results, generated from `results/*.json` |
| `findings/` | one file per finding: claim, objective, repro and raw output, evidence level, prior art, draft issue |
| `repro.py`, `repro/` | minimal repros on real framework code |
| `experiments/` | toy learning experiment E1 (preregistered), `e3_calibration/` (E3, E3b), `counterexample/`, framework checks (`verl_multitraj_rs/`, `verl9130_check/`, `nemo_std/`, `slime_whiten/`); `drift_qwen.py` is a harness-era script that was never run |
| `docs/` | RELATIONS.md (generated), TRIAGE_NOTES.md (working log), matrix_notes/ |
| `tools/unit_audit.py` | log-only audit: from per-token log-probs, episode and row ids, reports how often row-level and episode-level GSPO clip decisions differ (27 tests, cross-checked against verl's loss) |
| `experiments/e4_gpt2_replay/` | GPT-2 storage-unit replay (preregistered; done: sub-noise at all 12 points, see E4_RESULTS.md and E4_EXPLORATORY.md) |
| `experiments/e6_qwen_replay/` | Qwen2.5-0.5B-Instruct storage-unit replay (preregistered; done: sub-noise, see E6_RESULTS.md and E6_EXPLORATORY.md) |
| `experiments/e7_batch_scaling/` | E7 batch scaling at fixed θ (preregistered; PROTOCOL.md, `runs/PROTOCOL_VERDICTS.md`, committed `runs/*/analysis.json`) |
| `experiments/e8_online/` | E8 paired online runs (preregistered; PROTOCOL.md, RESULTS.md, `runs/<arm>/analysis.json`) |
| `NOTE.md`, `paper/` | technical note; paper (`paper/main.pdf`, tables generated by `paper/make_e7_tables.py`) |
| `reproduce.py` | one-command check: mechanism, tests, and every committed E7/E8 analysis recomputed |
| `MATH.md` | harness-era theory notes (superseded by THEORY.md) |
| `history/` | superseded session notes (REPORT, REVIEW_PACKET, NEXT, blog draft), kept because preregistrations cite them |

### Adding an adapter
Subclass `unitprobe.adapters.base.Adapter`. In `load()`, import or AST-extract the framework's
code; in `loss(mode, batch, lps, runtime)`, return the scalar whose gradient with respect to the
log-prob leaves is what one optimizer step back-propagates. List every stub or emulation in the
module docstring, register it in `unitprobe/adapters/__init__.py`, and pin the commit in
`frameworks.lock`.
