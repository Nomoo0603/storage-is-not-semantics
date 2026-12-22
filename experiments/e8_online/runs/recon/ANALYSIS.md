## E8 recon arm: 3 iterations (experiments/e8_online/runs/recon)

- clip fraction at minibatch 1 (episode unit, all tokens): mean 0.106 (range 0.0789–0.132); turn unit 0.199
- mean <Delta_s, Delta_t> (s != t): 0.325 ± 0.976 (z 0.333): systematic part persists along the trajectory: **False**
- control, same for xi: -0.804 ± 1.45 (within 1.96 SE of 0: True)
- noise per step V = mean |xi|^2 = 7.89; mean |Delta|^2 per step 2.71 (rho^2 per step 0.343)
- horizon T* = V / U = **24.3 steps** (95% CI 3.52–inf); n* = 8 T* = 194 groups
- expected crossing of |sum Delta|^2 and |sum xi|^2: T_cross = 1 + (V - m)/U = **17 steps** (95% CI 3.42–inf)
- E4's 15–26-step prediction (a crossing, compared with T_cross): **consistent**
- observed: |sum Delta|^2 first reaches |sum xi|^2 at iteration None (one trajectory; descriptive)
- verl's compute_episode_log_ratio from stored episode ids vs direct episode statistic: max |diff| 1.03e-10
- correction end to end vs episode arm (3 iterations): rollouts identical [True, False, False]; credit rel. diff max 7.02e-07; verl statistic max |diff| 1.03e-10; parameters after 3 iterations: rel. L2 diff 1.21e-06, bitwise False, diff / distance moved 0.395
- lag structure of <Delta_s, Delta_t>: lag 1: -0.173 ± 0.0402 (cos -0.097); lag 2: 1.3 ± nan (cos 0.386)
