# Report (session of 2026-12-14)

## Bottom line
Nothing found in this session is a **new class** beyond the existing per-segment result. Here is what is
real:

1. **The baseline class shows up in a second framework.**
   - miles computes GSPO's ratio and OPSM's KL per sibling sample.
   - Its own comments make the rollout the unit for rewards and loss weights.
   - Evidence: level 3, repro on the real functions. Not reported upstream.
   - findings/002.
2. **An extension of a known issue.**
   - SkyRL's step-wise KL loss, which is on by default, is a mean over step rows. Its weights are
     neither episode-weighted nor token-weighted.
   - SkyRL#1278 and draft PR #1432 do not list it.
   - Evidence: level 3. The effect is small at the default coefficient.
   - findings/003.
3. **A toy learning effect for the baseline mechanism.**
   - Pre-registered, 20 paired seeds: per-segment GSPO ratios lose 3-8% of final reward against
     per-episode ratios, in every setting.
   - The loss grows with off-policy-ness, and the clip fraction is the mechanism.
   - This is a toy, not slime.
   - experiments/RESULTS.md.
4. **A harness that rediscovers known bugs on its own.**
   - Two open upstream bugs: slime#2560 and verl#9130.
   - Two documented behaviours: TRL bnpo and NeMo RL's leave-one-out std.
   - All four were found with no prior knowledge, in each case after others had found them.
     That validates the method. They are not discoveries.
5. **Negative results, kept.**
   - SkyRL (token_mean, prompt_mean, cispo, rloo) and prime-rl pass every relation at every
     probe point, including split, DP and micro-batch.
   - NeMo RL passes every DP and micro-batch relation.
   - These modern frameworks fold one global normaliser into the loss.
   - The accounting-unit class survives where per-row **sequence statistics** (GSPO ratio,
     OPSM KL, sequence_mean, KL loss) meet multi-row episodes.
6. **H9 is not supported.**
   - slime's dropped trailing rollouts are the highest-index prompts, not the longest.
   - Counts do not vary on the default path.
   - What remains is a silent config-validation gap (findings/006).

## Coverage
| framework | commit | adapter | cells | result |
|---|---|---|---|---|
| slime | 8ec3d9ed | yes | 486 | baseline (001); known #2560 (004); H9 (006) |
| miles | 6a304fee | function-level repro only | - | same class (002) |
| verl | 6e278ed7 | yes | 540 | known #9130 (005) |
| TRL | a7eb9226 | yes | 486 | bnpo documented; eps approximations |
| SkyRL | 22151940 | yes | 648 | known #1278; KL extension (003); otherwise clean |
| prime-rl | 8b7ae88b | yes | 216 | clean except documented R10 |
| NeMo RL | ecdd5930 | yes | 432 | LOO-std documented; DP and micro-batch clean |
| OpenRLHF / ROLL | pinned in frameworks.lock | **no** | - | not started (deferred; see NEXT.md) |

## Deviations from the brief (said plainly)
- **Rebuilt from scratch.** `unitprobe.zip`, `moat_thesis.md`, the 33 tests and
  REVIEW_PACKET.md were not in the workspace, so the harness was rebuilt and the test count
  differs (26 new tests).
- **No real-model drift.** The real-model step needs huggingface.co, which this container
  cannot reach. `experiments/drift_qwen.py` is ready for an Apple-silicon laptop and was self-tested only on
  random weights.
- **Adapters not built.** The 8th adapter (OpenRLHF or ROLL) and a miles adapter were not
  built. The pivot rule ("direction looks weak after 5+ frameworks") applied, so the time went
  to triage, consequences and packaging.
- **Combinations not run.** Two-feature combinations and a TIS / rollout-mismatch probe were
  not run.
- **Nothing filed.** Nothing was filed, posted or sent. All upstream text is drafts inside
  findings/.
