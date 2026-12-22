# The bet, and how it dies (written before any benchmark bug was read)

## Directions scored (1 = poor, 5 = strong)

| direction | novelty | importance to training teams | decisive on a laptop / this CPU | odds of adoption | notes |
|---|---|---|---|---|---|
| **2+3: RL-semantic differential search, validated on a benchmark of real fixed bugs, with a measured "cheapest exposing probe"** | 3 | 4 | **5** | 3-4 | The method is partly prior art (polgrad, TTrace, TrainCheck; see LEDGER.md). Two parts are open: the benchmark, and the measurement of *which axes* real bugs needed. CPU-only on extracted real code. |
| 4+5: consequence and prediction (same trajectories, different trainer semantics → different learned behaviour; predict which matters) | 3 | 4 | 2 | 2 | The real-model part needs real-model drift numbers from an Apple-silicon laptop outside this container (Q2). Here it would stay toy-only, which we already have (E1). |
| 1: theory of invisibility at a test point | 1 | 2 | 5 | 1 | It re-derives θ = θ_old surrogate theory. Dropped. |

**Primary bet: directions 2+3.** It is the default bet. The ledger did not show it already done:
no corpus of fixed RL post-training gradient bugs exists, and no tool measures which test axes
expose them. Directions 4+5 wait for `results/drift/`.

## Claim the experiment can establish or destroy
> Over real gradient-semantics bugs that RL post-training frameworks have already fixed, a
> fixed-layout, loss-only, off-policy differential test (the polgrad-style baseline) misses a
> material fraction. A search that also varies the **layout** (micro-batch, DP, padding, row
> order) and the **accounting unit** (one episode as several rows) catches them blind, with
> small shrunk counterexamples and no false positives on the fixed code.

## Arms (identical generator, budget and shrinker; only the allowed axes differ)

| arm | policy offset δ | layout varied | accounting unit varied | oracle |
|---|---|---|---|---|
| A0 "status-quo unit test" | 0 (on-policy) | no | no | differential vs a reference of the declared objective |
| A1 "polgrad-style" | σ ∈ {0.05, 0.3} | no | no | same |
| A2 "+layout" | σ ∈ {0, 0.05, 0.3} | yes | no | reference + layout relations |
| A3 "full" | σ ∈ {0, 0.05, 0.3} | yes | yes (if the SUT has multi-row episodes) | reference + layout + accounting + group/reward relations (R06-R11), attributed per relation |
| A3-on | 0 only | yes | yes | as A3; measures on-policy invisibility (Q1a) |

- **Budget.** At most 60 random trials per arm per SUT. Each trial is one random batch at one
  probe point, under every relation the arm allows.
- **Detection.** A credit mismatch beyond 1e-5 relative that is not a pure positive rescaling.
  Pure rescalings are reported as **scale** and counted only in a secondary analysis.
- **Shrinker.** A fixed greedy delta-debugging pass over: groups, episodes, rows, row length,
  mask holes, δ → 0, rewards to {0,1}, micro-batch and DP count.

## Benchmark selection rule (declared now)
- **Candidate pool.**
  - Commits in the 9 cloned frameworks whose subject matches *fix|bug|correct|wrong|incorrect|mismatch*
    **and** *loss|normali[sz]|aggregat|grad accum|token mean|seq mean|advantage|kl|ratio|clip|micro batch|mask|scale|denominator|divis*.
    Counts: slime 30, miles 44, verl 132, trl 109, prime-rl 52, SkyRL 42, nemo-rl 96,
    OpenRLHF 47, ROLL 21.
  - Plus the two bugs the project owner named: the transformers gradient-accumulation bug and slime #2457.
- **Inclusion criteria.**
  1. The fix changes the numeric gradient or update for some valid input under a documented
     config. Crash-only, logging, metrics and performance fixes are excluded.
  2. The changed code lies on the rewards→advantages→loss→reduction→accumulation path.
  3. The pre-fix and post-fix code can both be extracted or imported at their commits, and run
     on a CPU.
  4. The intended objective is stated by the fix PR, the docs or the cited paper.
- **Screening order.** The named bugs first. Then each framework in the order above, newest
  first. Every screened candidate is logged with its exclusion reason in
  `benchmark/SCREENING.md`. Target 5-10 included bugs.
- **Frozen artefacts.**
  - `unitprobe/difftest.py`: generator, arms, oracles, shrinker.
  - `unitprobe/spec.py`: reference objectives. Advantages: grpo, dr_grpo, rloo, batch_whiten
    and raw. Policy term: PPO clip with optional dual clip, vanilla and GSPO-seq.
    Aggregation: token_mean, seq-mean-token-mean/-sum/-sum-norm and token_sum. KL as loss:
    k1, k2 and k3.
  - `tests/test_difftest.py`: 3 toy controls, all passing.
  - Layout relations: R01-R05 and R12-R14. Accounting relations: R15-R18. Group/reward
    relations: R06-R11.
- **Blindness.** The generator, relations, arms, reference objectives and shrinker are frozen
  in the commit that adds this file and `unitprobe/difftest.py`, before any fix diff is read.
  - Bug adapters are written afterwards. Each adapter is **one piece of code run at two commits**
    (pre-fix and post-fix), so it cannot encode the bug without also flagging the fixed code.
  - Any reference objective added after the freeze is logged, and that bug is marked
    "reference post hoc".
  - Known caveat: I already knew the GA bug and the Dr.GRPO divisor class when writing the
    relations. Those bugs are marked "class known at design time".

## Kill criteria (any one kills the stated claim; the result is recorded either way)
- **K-A, no benchmark.** Fewer than 5 qualifying bugs built within the session. → The
  benchmark bet dies. Fall back to the verl multi-trajectory hunt and to directions 4+5 once
  `results/drift/` exists.
- **K-B, nothing beyond prior art.** A1 (polgrad-style) detects every bug that A3 detects, or
  every bug but one. → The "layout/accounting-aware search is needed" claim dies. Only the
  benchmark and the negative result remain.
- **K-C, unreliable method.** A3 detects fewer than 60% of included bugs, **or** raises any
  flag on post-fix code or negative controls (SkyRL token_mean, prime-rl, NeMo RL) that is not
  traced to a genuine remaining bug. → The method as specified dies.
- **K-D, on-policy framing.** 80% or more of A3's detections are also made by A3-on. → "You
  must test off-policy" dies as a headline. The layout and accounting framing may survive.

**What would count as "something":**
- A3 detects 80% or more, with 0 unexplained false positives.
- The median shrunk counterexample is 8 response tokens or fewer.
- A1 misses 2 or more bugs that A3 catches.
