# What the bug benchmark does and does not show (audit, 2026-12-17)

This note corrects how the benchmark's headline numbers were presented. It changes no
result. Every number below is already in `RESULTS.md`, `HELDOUT.md` or `SCREENING.md`.
What is new here is which claims those numbers support.

## The headline, restated with its denominators
| claim as previously stated | what the data supports |
|---|---|
| "layout and accounting relations catch 6/8" | 6/8 **built** bugs and 6/10 **qualifying** bugs (2 were not built). All 10 were read before rules v4 were written, so the rate is **retrospective** (`RESULTS.md`, "Read the v4 section as retrospective"). |
| "a reference check at one layout catches 2/8" | True. But that arm (A1) **cannot** detect a bug that only appears when the layout varies (see 3). The 6/8 vs 2/8 contrast mostly measures "layout bugs need layout variation". That is close to true by construction. |
| "held-out: 3/5" | 3 of 5 pre-registered held-out bugs (4 built). Of those 3: one is a semantic bug that the reference arms also catch (slime-1372). The other two are **the same defect class**, "mean of per-micro-batch token means" (openrlhf-df78645, skyrl-1296), with identical pre-side flag counts. **In held-out terms, the layout relations have seen one class, twice.** |
| "accounting relations (R15-R18) add detections" | On the held-out set, **A3 = A2**. The accounting relations added nothing there. Their only catches (slime-2457, skyrl-1507) are in the built set, which was read before the rules were frozen. |
| "polgrad-style baseline" | A1 is **our reimplementation** of polgrad's idea: an off-policy differential check of ∂L/∂logπ against a reference at σ ∈ {0.05, 0.3}. **It is not polgrad.** polgrad 0.2.1 itself has not been run on this benchmark. |

## Specific weaknesses
1. **Selection bias.**
   - The bug pool was screened by the person who wrote the relations, knowing the target
     classes (LEDGER C10: Dr.GRPO and SkyRL #1278 were known while writing R12-R18).
   - SCREENING.md discloses one deviation: built bugs were reordered by ease.
   - The held-out protocol removes the reordering. It does not remove the class prior.
2. **Correlated held-out catches.** See the table. The effective held-out evidence for
   layout relations is n_classes = 1. The confidence interval on "held-out detection
   rate" is very wide: 3/5 has a Wilson 95% interval of about [0.23, 0.88], and it is wider
   still if the two same-class bugs are treated as one draw.
3. **Structurally blind baseline.**
   - Arms A0 and A1 evaluate each trial at one canonical layout: one micro-batch, one DP
     rank, one row per episode.
   - A defect in micro-batch or DP reduction is the identity map at that layout, so A0/A1
     cannot see it at any σ.
   - The fair comparison for the layout class is an **expert invariance test**, such as
     verl #8637's minibatch-invariance tests or verl #8984's "move the cut" test.
     **It has not been run.** That comparison could plausibly reach the same 6/8, and the
     benchmark does not rule that out.
4. **Glue dependence.** Two of the three held-out catches depend on side-specific glue:
   - `skyrl_1296.py`: the fix changes worker.py lines that are transcribed by hand per
     side (pre: gradient × 1/micro-batch count; post: loss × dp_size).
   - `openrlhf_df78645.py`: different real functions are imported per side, because the
     fix adds `aggregate_loss` and `get_loss_batch_info`.

   The transcriptions follow the code at each commit, and the DP collectives are emulated.
   A transcription error would show up as a false detection or a false pass, and only a
   run inside the real trainer would rule that out. Not done.
5. **Pure rescalings are invisible.** verl-5366, TRL #6024 and verl #5417 are all misses.
   Any scale-only defect passes every relation, by design. Adam largely absorbs a constant
   scale. It does not absorb a data-dependent one. See THEORY.md §5.
6. **Off-policy points added nothing.** Every first detection happened at σ = 0
   (kill criterion K-D triggered). So the off-policy machinery is unvalidated as a
   detector on this benchmark.
7. **Finding 008 was not found by the harness.** It came from targeted, agent-assisted
   code reading, and it had already been identified publicly by an automated reviewer
   (`findings/008`).

## The comparison that was missing: now run (2026-12-17, EXPERIMENTS.md T1)
Both the five simplest expert tests and polgrad 0.2.1 itself have now been run on the same
12 bug SUTs.

| arm | bugs detected |
|---|---|
| five expert tests, one fixed batch, on-policy | 7/12 |
| polgrad 0.2.1 | 2/12 (2/2 inside its documented scope) |
| A1, our reference check | 3/12 |
| A3, the harness | 9/12 |
| A1 ∪ five tests | **10/12** |

Every layout catch of the harness is reproduced by the five tests at σ = 0. The harness's
search, declarations, off-policy points and shrinking added no detection. **The bug
benchmark therefore does not support the harness as a contribution.**

What survives:
- **Move-the-cut at an off-policy point.** It is the only test that sees GSPO's ratio-unit
  dependence on current slime and SkyRL code. It passes at σ = 0 and fails at σ = 0.05.
- **Strict equality.** It catches the rescaling bugs (verl-5366, and verl-5417 via
  polgrad) that the harness's scale-tolerant oracle ignores.
