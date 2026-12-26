# `truncated_noise` S1: half-space truncated noise on `jacobian` states

Progress = extra 8-step hand displacement toward the target vs plain N(0, I) samples (cm, median over states of the per-state median); on pi0 = share of samples as close to one of pi0's plain samples as plain samples are to each other (95th pct); |z|²/n over the action block (prior 1 ± 0.076).

| group | n | plain | c = 2 | c = 3 | c = 4 | c = 5 |
|---|---:|---|---|---|---|---|
| all | 517 | +0.00 cm, 0.94, 0.997 | +0.68 cm, 0.82, 1.011 | +0.97 cm, 0.66, 1.026 | +1.27 cm, 0.47, 1.046 | +1.56 cm, 0.31, 1.071 |
| free | 380 | +0.00 cm, 0.94, 0.998 | +0.71 cm, 0.81, 1.010 | +0.98 cm, 0.65, 1.026 | +1.30 cm, 0.45, 1.047 | +1.62 cm, 0.30, 1.070 |
| decision | 38 | +0.00 cm, 0.94, 0.994 | +1.08 cm, 0.90, 1.015 | +1.31 cm, 0.87, 1.025 | +1.91 cm, 0.77, 1.041 | +2.32 cm, 0.66, 1.076 |
| holding | 105 | +0.00 cm, 0.94, 0.996 | +0.53 cm, 0.82, 1.012 | +0.78 cm, 0.64, 1.025 | +1.02 cm, 0.43, 1.046 | +1.34 cm, 0.26, 1.073 |

Matched residual for the closed loop: 1.30 cm per 8 steps (free space, c = 4).
