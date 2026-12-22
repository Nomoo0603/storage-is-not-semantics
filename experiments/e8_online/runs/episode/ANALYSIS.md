## E8 episode arm: 32 iterations (experiments/e8_online/runs/episode)

- clip fraction at minibatch 1 (episode unit, all tokens): mean 0.125 (range 0–0.345); turn unit 0.194
- mean <Delta_s, Delta_t> (s != t): 0.163 ± 0.097 (z 1.68): systematic part persists along the trajectory: **True**
- control, same for xi: 0.00104 ± 0.234 (within 1.96 SE of 0: True)
- noise per step V = mean |xi|^2 = 11.3; mean |Delta|^2 per step 2.72 (rho^2 per step 0.242)
- horizon T* = V / U = **69.2 steps** (95% CI 31.5–inf); n* = 8 T* = 554 groups
- expected crossing of |sum Delta|^2 and |sum xi|^2: T_cross = 1 + (V - m)/U = **53.5 steps** (95% CI 23.8–inf)
- E4's 15–26-step prediction (a crossing, compared with T_cross): **consistent**
- observed: |sum Delta|^2 first reaches |sum xi|^2 at iteration 15 (one trajectory; descriptive)
- E7 at fixed theta: n* 59.4 groups (CI 49.8–73.6), i.e. T* 7.43 steps at 8 groups; predicted crossing T_c(8) 6.02 (CI 4.95–7.67)
- lag structure of <Delta_s, Delta_t>: lag 1: 0.803 ± 0.141 (cos 0.294); lag 2: 0.225 ± 0.156 (cos 0.0891); lag 4: 0.264 ± 0.155 (cos 0.0801); lag 8: 0.401 ± 0.193 (cos 0.122); lag 16: -0.095 ± 0.141 (cos -0.0491)
