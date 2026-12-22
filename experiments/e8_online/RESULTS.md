# E8 results: paired online runs (episode / recon / turn)

Preregistered in `PROTOCOL.md` (commit b1c4f76, before any confirmatory gradient; deviation log added in 8488a6c). The code that ran is `e8_online.py` and
`analyze_e8.py` as of commit e4c46be, unchanged since then. Every number below comes from the
committed `runs/<arm>/analysis.json` (raw report: `runs/<arm>/ANALYSIS.md`). The one exploratory
check is labelled as such.

## Commands (run by `experiments/e7_batch_scaling/chain_conf.sh`, lines 44–49)
    .venv/bin/python experiments/e8_online/e8_online.py episode 32 3e-7 --tag episode   # 18:35:13 to 20:32:24 UTC, exit 0
    .venv/bin/python experiments/e8_online/e8_online.py recon 3 3e-7 --tag recon        # 20:32:24 to 20:45:58, exit 0
    .venv/bin/python experiments/e8_online/e8_online.py turn 16 3e-7 --tag turn         # 20:45:58 to 21:50:52, exit 0
    .venv/bin/python experiments/e8_online/analyze_e8.py runs/episode runs/turn --e7 <E7 pooled analysis.json>
    .venv/bin/python experiments/e8_online/analyze_e8.py runs/recon --recon-vs runs/episode
The episode arm is the restart from iteration 0 recorded in the protocol's deviation log.

## Verdicts
| | rule (PROTOCOL.md, `analyze_e8.py` line) | result | verdict |
|---|---|---|---|
| **E8-H1** persistence, episode arm | U_Δ > 0 with z > 1.645 (l. 118) | U_Δ = 0.163 ± 0.097, z = 1.68 | **confirmed, marginally** |
| **Control** | \|U_ξ\| ≤ 1.96 SE in each arm | episode 0.001 ± 0.234; turn −0.284 ± 0.353 | passes in both arms |
| **E8-H2** E4's 15–26 steps | consistent if the 95% interval for T_cross overlaps [15, 26] (l. 126); promoted only if E7's H4 is also consistent | T_cross = 53.5 steps [23.8, ∞) | **consistent but not promoted**: E7's H4 failed, so the 15–26 figure stays withdrawn |
| **E8-H3** agreement with E7 (descriptive) | T\* and T_cross online vs E7's n\*/8 and T_c(8) | online T\* = 69 [31, ∞), T_cross = 53.5 [24, ∞); E7 T\* = 7.4 [6.2, 9.2], T_c(8) = 6.0 [5.0, 7.7] | **online horizons are longer**: T\* about 9× at the point estimate, at least about 4× at the 95% lower limit (31 vs 7.4); the intervals do not overlap |
| **Recon 1** credit | rel. diff ≤ 1e-5 in every minibatch-1 group (asserted, `e8_online.py:245`) | max 7.0e-7 | passes |
| **Recon 2** verl statistic | max \|diff\| ≤ 1e-6 | 1.03e-10 | passes |
| **Recon 3** rollouts and parameters | identical rollouts; parameters after 3 iterations rel. L2 ≤ 1e-5; not applicable after a rollout divergence | rollouts identical at iteration 0 only; parameters 1.2e-6 | **not applicable from iteration 1** (rollouts diverged); see below |

## Numbers
| per step (one minibatch of 8 groups) | episode arm (32 it.) | turn arm (16 it.) | E7, fixed θ (pooled, mid drift) |
|---|---|---|---|
| clip fraction at minibatch 1, episode unit (mean, range) | 0.125 (0–0.345) | 0.149 (0.013–0.397) | 0.196 |
| clip fraction, turn unit | 0.194 | 0.196 | 0.261 |
| mean ‖Δ_t‖² | 2.72 | 2.24 | 2.98 (= ‖b‖² + tr Σ_Δ/8) |
| noise V = mean ‖ξ_t‖² | 11.3 | 11.8 | 9.18 (= tr Σ_G/8) |
| U_Δ = mean over s ≠ t of ⟨Δ_s, Δ_t⟩ | 0.163 ± 0.097 | −0.006 ± 0.058 | ‖b‖² = 1.24 |
| T\* = V/U_Δ (steps) | 69 [31, ∞); n\* = 8T\* = 554 | ∞ [110, ∞) | 7.4 |
| T_cross = 1 + (V − m)/U_Δ (steps) | 53.5 [23.8, ∞) | ∞ [90, ∞) | 6.0 [5.0, 7.7] |
| observed first crossing of ‖ΣΔ‖² and ‖Σξ‖² (one trajectory) | iteration 15 | none in 16 | — |
| mean reward over iterations (no claim) | 0.281 (first 16: 0.273) | 0.272 | — |

E7's expected values at 8 groups come from the pooled E7 analysis (U and trS matrices in
`experiments/e7_batch_scaling/runs/pooled_confA_mid+confB_mid/analysis.json`): ‖b‖² = 1.2357,
tr Σ_Δ = 13.92, tr Σ_G = 73.42.

Lag structure of ⟨Δ_s, Δ_t⟩ in the episode arm (mean ± SE over pairs; descriptive):
lag 1: 0.80 ± 0.14 (mean cos 0.29); lag 2: 0.22 ± 0.16; lag 4: 0.26 ± 0.16; lag 8: 0.40 ± 0.19;
lag 16: −0.10 ± 0.14. At fixed θ, two disjoint 8-group batches have E⟨Δ_B, Δ_B′⟩ = 1.24, about
0.42 of E‖Δ_B‖².

## What this says
- **Per step, the discrepancy is about as large online as at fixed θ** (‖Δ‖² 2.72 vs 2.98; noise
  11.3 vs 9.2). **Across steps, it decorrelates.** The inner product of consecutive steps'
  discrepancies is 0.80 ± 0.14, about 0.65 of E7's ‖b‖² = 1.24; steps 16 apart give −0.10 ± 0.14. Averaged over
  all pairs, U_Δ = 0.16, about 1/8 of ‖b‖² (this average depends on the 32-step window). So the
  systematic part accumulates more slowly than E7's fixed-θ model predicts: T\* is about 9×
  longer at the point estimate and at least about 4× at the 95% lower limit. It still persists
  (E8-H1), but only marginally.
- **The one observed trajectory.** The accumulated ‖ΣΔ‖² exceeded the accumulated ‖Σξ‖² from
  iteration 15 to 29 (ratio 1.02–1.62), fell to 0.98 at 30, was 1.03 at 31 and 0.69 at 32
  (`curve` in `runs/episode/analysis.json`). ‖ΣΔ‖² includes the per-step variance as well as the
  systematic part, and this is a single noisy path, so it does not test T\*.
- **Design difference, not a tested cause.** In E7 every group sees the same drift: one Adam step
  on a fixed pool. In E8 the drift at iteration t is that iteration's own minibatch-0 Adam step,
  so it changes every iteration (minibatch-1 clip fraction ranges 0–0.35). E7 listed "one drift
  direction" as a limit. If b depends on the drift direction, its alignment across steps falls,
  which is what E8 shows. This was not isolated.
- **E7's n\* is a per-update statement.** For one update whose n groups share one drift, E7's
  n\* = 59 is where the systematic part equals that update's noise. Accumulated over 8-group
  online steps in this run, it reaches the accumulated noise only after T\* ≈ 69 steps (95% lower
  limit 31), i.e. about 554 groups.
- **Approximate interval (limit stated in advance).** The jackknife treats iterations as
  exchangeable. Adjacent iterations are correlated (lag 1 above), so the SE is approximate. With
  z = 1.68 against a threshold of 1.645, E8-H1 could go either way under a better interval.

## Turn arm (descriptive, as preregistered)
No persistent part is detected over its 16 iterations (U_Δ = −0.006 ± 0.058, z −0.10).
**Exploratory** (`exploratory_prefix.py`, not preregistered, run after the results were read):
the same estimator on the episode arm's first 16 iterations gives U_Δ = 0.29 ± 0.21 (z 1.40). The
two arms differ by 0.30 ± 0.22 (z ≈ 1.4), so over the same horizon they cannot be told apart.
Rewards: 0.272 (turn) vs 0.273 (episode, first 16), means over iterations of single trajectories;
no claim about task performance, as preregistered. The parameter distance between the arms
(listed in the protocol) has not been computed; it is not reported here.

## Recon arm: the correction end to end
- Criteria 1 and 2 pass (above).
- Criterion 3:
  - The iteration-0 rollouts are identical (same rollout SHA-1, 77883c66a3…, common seeds).
  - After that one update, the parameter fingerprints of the recon and episode arms differ by
    1.35e-6 on a value of −6.2e4, which is the fp32 summation-order difference the protocol
    anticipates.
  - From iteration 1 on, the rollouts differ (fingerprint differences 3.6e-3 and 8.4e-3).
  - By the protocol, criterion 3 is therefore not applicable from iteration 1, and this is
    reported as a floating-point effect. The token that first flipped was not located.
- After 3 iterations the parameters differ by 1.2e-6 relative L2. That is below the 1e-5
  threshold, but it compares arms trained on different rollouts: the difference is 0.39 of the
  distance the parameters moved. **Measured against the parameter norm, the preregistered
  threshold was too loose to say anything.** The informative end-to-end evidence is iteration 0
  (identical rollouts, rounding-level parameter difference) together with criteria 1 and 2.

## Limits
- One trajectory per arm.
- GPT-2 124M on one toy game; lr 3e-7 chosen for realistic clipping; 32 and 16 iterations.
- The online clip fraction (0.125) is below E7's mid drift (0.196), as the smoke test showed
  before the protocol was fixed.
- E8-H3 compares against E7's mid drift only. Of E7's secondary runs, confA_high completed after
  this draft and is not yet reported; confA_low was interrupted; confC was not started.
