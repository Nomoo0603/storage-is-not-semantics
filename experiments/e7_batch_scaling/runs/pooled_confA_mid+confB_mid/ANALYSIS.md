## confA_mid + confB_mid  (pool confA+confB, full, 512 groups, 427 informative)
- episode-unit clip fraction (all tokens / A≠0 tokens): 0.196 / 0.242; turn-unit: 0.261; in band [0.05, 0.30]: True
- gate, correction credit bitwise equal to episode credit at every group: False; fp parameter-gradient rel. diff (separate VJPs): 5.4e-07, 7.8e-07, 9.5e-07
- sketch check (sketched/exact − 1 for |S|²): G -0.00, turn 0.02, perm 0.02, random 0.02, fixed16 0.00035, token 0.01
- largest single-group share of jackknife variance (θ_turn): 0.066
- sign-flip null (|z|>1.96 should be ~5%): 0.025 (z mean -0.10, sd 0.70)

| unit | θ = 1/n* | z | n* (95% CI), groups | class | β² = |b|²/|μ|² | κ (along μ) | cos(b, μ) | σ²_Δ/σ²_G | ρ at n = 8 / 64 / 512 |
|---|---|---|---|---|---|---|---|---|---|
| turn | 0.017 ± 0.002 | 10.15 | 59.411 [49.799, 73.621] | within production batch sizes (n* <= 512 groups) | 0.229 | 0.321 | 0.67 | 0.190 | 0.57 / 1.13 / 2.97 |
| perm | 0.018 ± 0.002 | 9.97 | 54.815 [45.810, 68.227] | within production batch sizes (n* <= 512 groups) | 0.248 | 0.408 | 0.82 | 0.196 | 0.58 / 1.17 / 3.09 |
| random | 0.012 ± 0.001 | 8.99 | 80.408 [66.015, 102.827] | within production batch sizes (n* <= 512 groups) | 0.169 | 0.349 | 0.85 | 0.178 | 0.53 / 0.99 / 2.56 |
| fixed16 | 0.012 ± 0.001 | 8.64 | 84.852 [69.156, 109.765] | within production batch sizes (n* <= 512 groups) | 0.160 | 0.348 | 0.87 | 0.189 | 0.53 / 0.97 / 2.49 |
| token | 0.099 ± 0.006 | 16.03 | 10.101 [9.000, 11.509] | within production batch sizes (n* <= 512 groups) | 1.347 | 0.663 | 0.57 | 0.524 | 1.15 / 2.62 / 7.16 |

- exploratory (not preregistered): component of b_turn orthogonal to μ, n*_⊥ = 108.260 [86.898, 143.550] groups (the part along μ only rescales the step)

- |b_turn − b_perm|² / |b_turn|² = 0.071 ± 0.015 (boundary placement beyond the length distribution)
- E4's accumulation prediction (T_c at n = 8 groups in 15–26 steps; T_c = (n* − n_×)/n): T_c(8) = 6.018 [4.951, 7.672] → **fails**

Direct observation, turn unit, one fixed partition into disjoint batches (pairs independent):

| n | pairs | mean |Δ_B|² | mean ⟨Δ_B, Δ_B'⟩ | mean |g_B − g_B'|²/2 | ρ²_obs |
|---|---|---|---|---|---|
| 1 | 256 | 15.159 ± 0.708 | 0.895 ± 0.234 | 72.595 ± 4.397 | 0.209 |
| 2 | 128 | 8.027 ± 0.357 | 1.245 ± 0.146 | 36.758 ± 2.326 | 0.218 |
| 4 | 64 | 4.636 ± 0.216 | 1.140 ± 0.141 | 19.386 ± 1.350 | 0.239 |
| 8 | 32 | 2.888 ± 0.128 | 1.241 ± 0.080 | 9.566 ± 0.788 | 0.302 |
| 16 | 16 | 2.065 ± 0.094 | 1.196 ± 0.085 | 4.687 ± 0.419 | 0.441 |
| 32 | 8 | 1.630 ± 0.062 | 1.280 ± 0.072 | 1.773 ± 0.156 | 0.919 |
| 64 | 4 | 1.455 ± 0.059 | 1.259 ± 0.063 | 1.075 ± 0.090 | 1.354 |
| 128 | 2 | 1.357 ± 0.013 | 1.285 ± 0.017 | 0.526 ± 0.119 | 2.582 |
| 256 | 1 | 1.321 ± nan | 1.250 ± nan | 0.190 ± nan | 6.959 |
