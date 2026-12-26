# `vlm_planner`, n = 50: Astra live on task 46 (soup -> basket)

## all starts: n = 50 per arm

| arm | success | rate (95 % CI) | median steps of the successes | Astra calls per episode |
|---|---:|---|---:|---:|
| pi0 alone | 11/50 | 0.22 (0.13–0.35) | 190 | 0.0 |
| Astra + noise | 50/50 | 1.00 (0.93–1.00) | 102 | 11.6 |
| Astra + residual | 49/50 | 0.98 (0.90–1.00) | 102 | 12.4 |

| comparison | only the first | only the second | exact McNemar p |
|---|---:|---:|---:|
| Astra + noise vs pi0 alone | 39 | 0 | 3.64e-12 |
| Astra + residual vs pi0 alone | 38 | 0 | 7.28e-12 |
| Astra + residual vs Astra + noise | 0 | 1 | 1 |

Failed starts: Astra + noise: []; Astra + residual: [140]

## new starts only (105-149): n = 45 per arm

| arm | success | rate (95 % CI) | median steps of the successes | Astra calls per episode |
|---|---:|---|---:|---:|
| pi0 alone | 9/45 | 0.20 (0.11–0.34) | 190 | 0.0 |
| Astra + noise | 45/45 | 1.00 (0.92–1.00) | 102 | 11.8 |
| Astra + residual | 44/45 | 0.98 (0.88–1.00) | 103 | 12.7 |

| comparison | only the first | only the second | exact McNemar p |
|---|---:|---:|---:|
| Astra + noise vs pi0 alone | 36 | 0 | 2.91e-11 |
| Astra + residual vs pi0 alone | 35 | 0 | 5.82e-11 |
| Astra + residual vs Astra + noise | 0 | 1 | 1 |

Failed starts: Astra + noise: []; Astra + residual: [140]

