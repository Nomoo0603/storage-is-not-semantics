## E8 turn arm: 16 iterations (experiments/e8_online/runs/turn)

- clip fraction at minibatch 1 (episode unit, all tokens): mean 0.149 (range 0.0128–0.397); turn unit 0.196
- mean <Delta_s, Delta_t> (s != t): -0.00594 ± 0.0582 (z -0.102): systematic part persists along the trajectory: **False**
- control, same for xi: -0.284 ± 0.353 (within 1.96 SE of 0: True)
- noise per step V = mean |xi|^2 = 11.8; mean |Delta|^2 per step 2.24 (rho^2 per step 0.19)
- horizon T* = V / U = **inf steps** (95% CI 110–inf); n* = 8 T* = inf groups
- expected crossing of |sum Delta|^2 and |sum xi|^2: T_cross = 1 + (V - m)/U = **inf steps** (95% CI 90.3–inf)
- E4's 15–26-step prediction (a crossing, compared with T_cross): **fails**
- observed: |sum Delta|^2 first reaches |sum xi|^2 at iteration None (one trajectory; descriptive)
- E7 at fixed theta: n* 59.4 groups (CI 49.8–73.6), i.e. T* 7.43 steps at 8 groups; predicted crossing T_c(8) 6.02 (CI 4.95–7.67)
- lag structure of <Delta_s, Delta_t>: lag 1: -0.192 ± 0.18 (cos -0.0736); lag 2: 0.223 ± 0.187 (cos 0.129); lag 4: -0.0139 ± 0.219 (cos -0.021); lag 8: -0.312 ± 0.218 (cos -0.135)
