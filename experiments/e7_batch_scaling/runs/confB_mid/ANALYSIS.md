## confB_mid  (pool confB, full, 256 groups, 208 informative)
- episode-unit clip fraction (all tokens / A≠0 tokens): 0.186 / 0.235; turn-unit: 0.248; in band [0.05, 0.30]: True
- gate, correction credit bitwise equal to episode credit at every group: False; fp parameter-gradient rel. diff (separate VJPs): 7.8e-07, 9.5e-07
- sketch check (sketched/exact − 1 for |S|²): G 0.00048, turn 0.02, perm 0.02, random 0.01, fixed16 0.01, token 0.01
- largest single-group share of jackknife variance (θ_turn): 0.117
- sign-flip null (|z|>1.96 should be ~5%): 0.015 (z mean -0.15, sd 0.75)

| unit | θ = 1/n* | z | n* (95% CI), groups | class | β² = |b|²/|μ|² | κ (along μ) | cos(b, μ) | σ²_Δ/σ²_G | ρ at n = 8 / 64 / 512 |
|---|---|---|---|---|---|---|---|---|---|
| turn | 0.015 ± 0.002 | 6.86 | 65.221 [50.731, 91.299] | within production batch sizes (n* <= 512 groups) | 0.243 | 0.340 | 0.69 | 0.175 | 0.55 / 1.08 / 2.83 |
| perm | 0.018 ± 0.003 | 6.84 | 55.244 [42.938, 77.437] | within production batch sizes (n* <= 512 groups) | 0.286 | 0.450 | 0.84 | 0.182 | 0.57 / 1.16 / 3.07 |
| random | 0.012 ± 0.002 | 6.07 | 86.479 [65.378, 127.692] | within production batch sizes (n* <= 512 groups) | 0.183 | 0.379 | 0.89 | 0.171 | 0.51 / 0.95 / 2.47 |
| fixed16 | 0.010 ± 0.002 | 6.20 | 95.696 [72.722, 139.889] | within production batch sizes (n* <= 512 groups) | 0.165 | 0.364 | 0.90 | 0.169 | 0.50 / 0.92 / 2.35 |
| token | 0.091 ± 0.009 | 10.17 | 11.002 [9.224, 13.628] | within production batch sizes (n* <= 512 groups) | 1.438 | 0.752 | 0.63 | 0.483 | 1.10 / 2.51 / 6.86 |

- exploratory (not preregistered): component of b_turn orthogonal to μ, n*_⊥ = 124.408 [88.792, 207.729] groups (the part along μ only rescales the step)

- |b_turn − b_perm|² / |b_turn|² = 0.088 ± 0.024 (boundary placement beyond the length distribution)
- E4's accumulation prediction (T_c at n = 8 groups in 15–26 steps; T_c = (n* − n_×)/n): T_c(8) = 6.726 [5.112, 9.831] → **fails**

Direct observation, turn unit, one fixed partition into disjoint batches (pairs independent):

| n | pairs | mean |Δ_B|² | mean ⟨Δ_B, Δ_B'⟩ | mean |g_B − g_B'|²/2 | ρ²_obs |
|---|---|---|---|---|---|
| 1 | 128 | 14.662 ± 0.994 | 1.016 ± 0.237 | 81.607 ± 7.327 | 0.180 |
| 2 | 64 | 7.839 ± 0.636 | 1.247 ± 0.216 | 36.948 ± 3.383 | 0.212 |
| 4 | 32 | 4.543 ± 0.304 | 1.074 ± 0.189 | 17.969 ± 2.051 | 0.253 |
| 8 | 16 | 2.809 ± 0.196 | 1.080 ± 0.115 | 9.221 ± 0.959 | 0.305 |
| 16 | 8 | 1.945 ± 0.173 | 1.188 ± 0.152 | 3.901 ± 0.396 | 0.498 |
| 32 | 4 | 1.566 ± 0.076 | 1.202 ± 0.055 | 2.345 ± 0.392 | 0.668 |
| 64 | 2 | 1.384 ± 0.037 | 1.199 ± 0.035 | 1.214 ± 0.000841 | 1.140 |
| 128 | 1 | 1.292 ± nan | 1.216 ± nan | 0.270 ± nan | 4.787 |

Cross-pool prediction from confA_mid:

| n | predicted |Δ_B|² | observed | within 2 SE | predicted cross | observed cross | within 2 SE |
|---|---|---|---|---|---|---|
| 1 | 15.655 | 14.662 ± 0.994 | True | 1.279 | 1.016 ± 0.237 | True |
| 2 | 8.467 | 7.839 ± 0.636 | True | 1.279 | 1.247 ± 0.216 | True |
| 4 | 4.873 | 4.543 ± 0.304 | True | 1.279 | 1.074 ± 0.189 | True |
| 8 | 3.076 | 2.809 ± 0.196 | True | 1.279 | 1.080 ± 0.115 | True |
| 16 | 2.178 | 1.945 ± 0.173 | True | 1.279 | 1.188 ± 0.152 | True |
| 32 | 1.729 | 1.566 ± 0.076 | True | 1.279 | 1.202 ± 0.055 | True |
| 64 | 1.504 | 1.384 ± 0.037 | True | 1.279 | 1.199 ± 0.035 | True |
| 128 | 1.392 | 1.292 ± nan | None | 1.279 | 1.216 ± nan | None |
