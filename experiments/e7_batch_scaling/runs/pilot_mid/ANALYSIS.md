## pilot_mid  (pool pilot, full, 128 groups, 106 informative)
- episode-unit clip fraction (all tokens / A≠0 tokens): 0.199 / 0.248; turn-unit: 0.254; in band [0.05, 0.30]: True
- gate, correction credit bitwise equal to episode credit at every group: False; fp parameter-gradient rel. diff (separate VJPs): 9.7e-07, nan
- sketch check (sketched/exact − 1 for |S|²): G 0.00045, turn 0.02, perm 0.02, random 0.01, fixed16 -0.01, token 0.01
- largest single-group share of jackknife variance (θ_turn): 0.079
- sign-flip null (|z|>1.96 should be ~5%): 0.010 (z mean -0.23, sd 0.70)

| unit | θ = 1/n* | z | n* (95% CI), groups | class | β² = |b|²/|μ|² | κ (along μ) | cos(b, μ) | σ²_Δ/σ²_G | ρ at n = 8 / 64 / 512 |
|---|---|---|---|---|---|---|---|---|---|
| turn | 0.016 ± 0.003 | 5.16 | 63.557 [46.070, 102.438] | within production batch sizes (n* <= 512 groups) | 0.262 | 0.356 | 0.69 | 0.174 | 0.55 / 1.09 / 2.87 |
| perm | 0.017 ± 0.003 | 5.00 | 58.031 [41.690, 95.440] | within production batch sizes (n* <= 512 groups) | 0.287 | 0.477 | 0.89 | 0.170 | 0.56 / 1.13 / 3.00 |
| random | 0.011 ± 0.002 | 4.85 | 92.673 [65.983, 155.619] | within production batch sizes (n* <= 512 groups) | 0.180 | 0.339 | 0.80 | 0.139 | 0.47 / 0.91 / 2.38 |
| fixed16 | 0.012 ± 0.003 | 4.46 | 85.550 [59.450, 152.503] | within production batch sizes (n* <= 512 groups) | 0.195 | 0.350 | 0.79 | 0.154 | 0.50 / 0.95 / 2.48 |
| token | 0.094 ± 0.013 | 7.45 | 10.680 [8.454, 14.496] | within production batch sizes (n* <= 512 groups) | 1.561 | 0.868 | 0.69 | 0.468 | 1.10 / 2.54 / 6.96 |

- exploratory (not preregistered): component of b_turn orthogonal to μ, n*_⊥ = 122.889 [77.249, 300.324] groups (the part along μ only rescales the step)

- |b_turn − b_perm|² / |b_turn|² = 0.089 ± 0.034 (boundary placement beyond the length distribution)
- E4's accumulation prediction (T_c at n = 8 groups in 15–26 steps; T_c = (n* − n_×)/n): T_c(8) = 6.562 [4.619, 11.327] → **fails**

Direct observation, turn unit, one fixed partition into disjoint batches (pairs independent):

| n | pairs | mean |Δ_B|² | mean ⟨Δ_B, Δ_B'⟩ | mean |g_B − g_B'|²/2 | ρ²_obs |
|---|---|---|---|---|---|
| 1 | 64 | 15.603 ± 1.402 | 1.240 ± 0.352 | 83.741 ± 9.174 | 0.186 |
| 2 | 32 | 8.422 ± 0.714 | 1.204 ± 0.284 | 40.395 ± 4.370 | 0.208 |
| 4 | 16 | 4.813 ± 0.378 | 1.213 ± 0.221 | 20.581 ± 3.100 | 0.234 |
| 8 | 8 | 3.013 ± 0.282 | 1.222 ± 0.244 | 8.560 ± 1.130 | 0.352 |
| 16 | 4 | 2.117 ± 0.203 | 1.357 ± 0.227 | 7.177 ± 3.780 | 0.295 |
| 32 | 2 | 1.737 ± 0.329 | 1.326 ± 0.349 | 1.673 ± 0.145 | 1.038 |
| 64 | 1 | 1.531 ± nan | 1.325 ± nan | 1.028 ± nan | 1.490 |
