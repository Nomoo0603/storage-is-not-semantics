## confA_mid  (pool confA, full, 256 groups, 219 informative)
- episode-unit clip fraction (all tokens / A≠0 tokens): 0.207 / 0.249; turn-unit: 0.274; in band [0.05, 0.30]: True
- gate, correction credit bitwise equal to episode credit at every group: False; fp parameter-gradient rel. diff (separate VJPs): 5.4e-07
- sketch check (sketched/exact − 1 for |S|²): G -0.00, turn 0.02, perm 0.02, random 0.02, fixed16 -0.01, token 0.00
- largest single-group share of jackknife variance (θ_turn): 0.072
- sign-flip null (|z|>1.96 should be ~5%): 0.030 (z mean -0.15, sd 0.80)

| unit | θ = 1/n* | z | n* (95% CI), groups | class | β² = |b|²/|μ|² | κ (along μ) | cos(b, μ) | σ²_Δ/σ²_G | ρ at n = 8 / 64 / 512 |
|---|---|---|---|---|---|---|---|---|---|
| turn | 0.018 ± 0.002 | 7.43 | 54.617 [43.221, 74.175] | within production batch sizes (n* <= 512 groups) | 0.219 | 0.316 | 0.68 | 0.206 | 0.59 / 1.17 / 3.10 |
| perm | 0.019 ± 0.003 | 7.20 | 53.963 [42.414, 74.158] | within production batch sizes (n* <= 512 groups) | 0.222 | 0.382 | 0.81 | 0.212 | 0.60 / 1.18 / 3.11 |
| random | 0.013 ± 0.002 | 6.56 | 76.251 [58.714, 108.725] | within production batch sizes (n* <= 512 groups) | 0.157 | 0.335 | 0.85 | 0.186 | 0.54 / 1.01 / 2.63 |
| fixed16 | 0.013 ± 0.002 | 5.98 | 76.456 [57.588, 113.712] | within production batch sizes (n* <= 512 groups) | 0.157 | 0.346 | 0.87 | 0.211 | 0.56 / 1.02 / 2.63 |
| token | 0.107 ± 0.008 | 12.64 | 9.367 [8.110, 11.087] | within production batch sizes (n* <= 512 groups) | 1.279 | 0.608 | 0.54 | 0.569 | 1.19 / 2.72 / 7.43 |

- exploratory (not preregistered): component of b_turn orthogonal to μ, n*_⊥ = 100.465 [75.652, 149.497] groups (the part along μ only rescales the step)

- |b_turn − b_perm|² / |b_turn|² = 0.060 ± 0.020 (boundary placement beyond the length distribution)
- E4's accumulation prediction (T_c at n = 8 groups in 15–26 steps; T_c = (n* − n_×)/n): T_c(8) = 5.423 [4.177, 7.728] → **fails**

Direct observation, turn unit, one fixed partition into disjoint batches (pairs independent):

| n | pairs | mean |Δ_B|² | mean ⟨Δ_B, Δ_B'⟩ | mean |g_B − g_B'|²/2 | ρ²_obs |
|---|---|---|---|---|---|
| 1 | 128 | 15.655 ± 0.977 | 1.040 ± 0.349 | 70.604 ± 5.502 | 0.222 |
| 2 | 64 | 8.348 ± 0.519 | 1.160 ± 0.193 | 35.510 ± 2.330 | 0.235 |
| 4 | 32 | 4.754 ± 0.332 | 1.221 ± 0.197 | 15.936 ± 1.203 | 0.298 |
| 8 | 16 | 2.987 ± 0.236 | 1.254 ± 0.154 | 9.206 ± 1.325 | 0.324 |
| 16 | 8 | 2.121 ± 0.140 | 1.176 ± 0.111 | 4.472 ± 1.129 | 0.474 |
| 32 | 4 | 1.649 ± 0.159 | 1.288 ± 0.114 | 1.822 ± 0.091 | 0.905 |
| 64 | 2 | 1.468 ± 0.131 | 1.321 ± 0.124 | 1.233 ± 0.336 | 1.191 |
| 128 | 1 | 1.394 ± nan | 1.327 ± nan | 0.468 ± nan | 2.980 |

Cross-pool prediction from confB_mid:

| n | predicted |Δ_B|² | observed | within 2 SE | predicted cross | observed cross | within 2 SE |
|---|---|---|---|---|---|---|
| 1 | 14.662 | 15.655 ± 0.977 | True | 1.181 | 1.040 ± 0.349 | True |
| 2 | 7.922 | 8.348 ± 0.519 | True | 1.181 | 1.160 ± 0.193 | True |
| 4 | 4.552 | 4.754 ± 0.332 | True | 1.181 | 1.221 ± 0.197 | True |
| 8 | 2.866 | 2.987 ± 0.236 | True | 1.181 | 1.254 ± 0.154 | True |
| 16 | 2.024 | 2.121 ± 0.140 | True | 1.181 | 1.176 ± 0.111 | True |
| 32 | 1.603 | 1.649 ± 0.159 | True | 1.181 | 1.288 ± 0.114 | True |
| 64 | 1.392 | 1.468 ± 0.131 | True | 1.181 | 1.321 ± 0.124 | True |
| 128 | 1.287 | 1.394 ± nan | None | 1.181 | 1.327 ± nan | None |
