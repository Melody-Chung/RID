# `truncated_noise`: one planner call, then truncated noise toward the target (pi0-LIBERO, closed loop)

## S1: offline calibration

Progress = extra 8-step hand displacement toward the target vs plain N(0, I) samples (cm, median over states of the per-state median); on pi0 = share of samples as close to one of pi0's plain samples as plain samples are to each other (95th pct); |z|²/n over the action block (prior 1 ± 0.076).

| group | n | plain | c = 2 | c = 3 | c = 4 | c = 5 |
|---|---:|---|---|---|---|---|
| all | 517 | +0.00 cm, 0.94, 0.997 | +0.68 cm, 0.82, 1.011 | +0.97 cm, 0.66, 1.026 | +1.27 cm, 0.47, 1.046 | +1.56 cm, 0.31, 1.071 |
| free | 380 | +0.00 cm, 0.94, 0.998 | +0.71 cm, 0.81, 1.010 | +0.98 cm, 0.65, 1.026 | +1.30 cm, 0.45, 1.047 | +1.62 cm, 0.30, 1.070 |
| decision | 38 | +0.00 cm, 0.94, 0.994 | +1.08 cm, 0.90, 1.015 | +1.31 cm, 0.87, 1.025 | +1.91 cm, 0.77, 1.041 | +2.32 cm, 0.66, 1.076 |
| holding | 105 | +0.00 cm, 0.94, 0.996 | +0.53 cm, 0.82, 1.012 | +0.78 cm, 0.64, 1.025 | +1.02 cm, 0.43, 1.046 | +1.34 cm, 0.26, 1.073 |

Matched residual for the closed loop: 1.30 cm per 8 steps (free space, c = 4).


## S3: closed loop

### task 46

| error | arm | success | mean steps | steps (successes, median) | first hold (median step; episodes held) | grasp error (cm) | planner calls | steered share | noise |z|²/n | container moved (cm) |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | pi0 alone | **2/10** | 370 | 252 | 188 (2) | 1.4 | 0.0 | 0.00 | 0.994 | 0.0 |
| 0 | truncated noise | **7/10** | 259 | 192 | 128 (8) | 0.9 | 2.9 | 0.65 | 1.035 | 0.0 |
| 0 | matched residual | **7/10** | 235 | 144 | 116 (8) | 1.1 | 2.9 | 0.67 | 0.986 | 0.0 |
| 0 | full residual | **0/10** | 400 | — | 40 (10) | 0.7 | 4.6 | 0.53 | 0.994 | 42.6 |
| 0 | best of 4 | **4/10** | 352 | 320 | 260 (4) | 1.4 | 1.9 | 0.86 | 0.998 | 0.0 |
| 3 | pi0 alone | **2/10** | 370 | 252 | 188 (2) | 1.4 | 0.0 | 0.00 | 0.994 | 0.0 |
| 3 | truncated noise | **8/10** | 246 | 192 | 60 (8) | 1.3 | 2.1 | 0.76 | 1.034 | 0.0 |
| 3 | matched residual | **7/10** | 232 | 160 | 104 (10) | 1.3 | 3.0 | 0.76 | 0.985 | 0.0 |
| 3 | full residual | **0/10** | 400 | — | 80 (9) | 1.4 | 4.7 | 0.44 | 0.994 | 38.2 |
| 3 | best of 4 | **2/10** | 370 | 252 | 216 (4) | 1.2 | 1.8 | 0.93 | 1.001 | 0.0 |

### task 58

| error | arm | success | mean steps | steps (successes, median) | first hold (median step; episodes held) | grasp error (cm) | planner calls | steered share | noise |z|²/n | container moved (cm) |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | pi0 alone | **0/10** | 400 | — | — (0) | — | 0.0 | 0.00 | 0.994 | 0.0 |
| 0 | truncated noise | **2/10** | 381 | 304 | 232 (2) | 5.4 | 1.3 | 0.99 | 1.047 | 0.0 |
| 0 | matched residual | **4/10** | 342 | 228 | 160 (4) | 4.1 | 1.4 | 0.99 | 0.993 | 0.0 |
| 0 | full residual | **6/10** | 279 | 168 | 116 (6) | 4.6 | 1.6 | 0.60 | 0.985 | 0.0 |
| 0 | best of 4 | **0/10** | 400 | — | — (0) | — | 1.0 | 1.00 | 0.999 | 0.0 |
| 3 | pi0 alone | **0/10** | 400 | — | — (0) | — | 0.0 | 0.00 | 0.994 | 0.0 |
| 3 | truncated noise | **2/10** | 372 | 260 | — (0) | — | 1.0 | 0.97 | 1.047 | 0.0 |
| 3 | matched residual | **4/10** | 346 | 244 | 152 (3) | 4.5 | 1.5 | 0.97 | 0.993 | 0.2 |
| 3 | full residual | **5/10** | 298 | 184 | 128 (5) | 4.7 | 1.5 | 0.58 | 0.988 | 0.0 |
| 3 | best of 4 | **0/10** | 400 | — | — (0) | — | 1.0 | 1.00 | 0.995 | 0.0 |

### both tasks

| error | arm | success | mean steps | steps (successes, median) | first hold (median step; episodes held) | grasp error (cm) | planner calls | steered share | noise |z|²/n | container moved (cm) |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | pi0 alone | **2/20** | 385 | 252 | 188 (2) | 1.4 | 0.0 | 0.00 | 0.994 | 0.0 |
| 0 | truncated noise | **9/20** | 320 | 200 | 168 (10) | 1.1 | 2.1 | 0.82 | 1.040 | 0.0 |
| 0 | matched residual | **11/20** | 288 | 192 | 148 (12) | 1.2 | 2.1 | 0.83 | 0.988 | 0.0 |
| 0 | full residual | **6/20** | 340 | 168 | 48 (16) | 1.2 | 3.1 | 0.57 | 0.988 | 14.7 |
| 0 | best of 4 | **4/20** | 376 | 320 | 260 (4) | 1.4 | 1.4 | 0.93 | 0.998 | 0.0 |
| 3 | pi0 alone | **2/20** | 385 | 252 | 188 (2) | 1.4 | 0.0 | 0.00 | 0.994 | 0.0 |
| 3 | truncated noise | **10/20** | 309 | 240 | 60 (8) | 1.3 | 1.6 | 0.86 | 1.038 | 0.0 |
| 3 | matched residual | **11/20** | 289 | 160 | 120 (13) | 1.6 | 2.2 | 0.86 | 0.988 | 0.0 |
| 3 | full residual | **5/20** | 349 | 184 | 100 (14) | 2.4 | 3.1 | 0.51 | 0.989 | 0.4 |
| 3 | best of 4 | **2/20** | 385 | 252 | 216 (4) | 1.2 | 1.4 | 0.96 | 1.000 | 0.0 |

## Decision rule

| error | trunc | matched residual | full residual | best of 4 | pi0 | first hold, unpaired medians: trunc / matched | first hold, paired (n): trunc / matched; trunc earlier / later |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 9 | 11 | 6 | 4 | 2 | 168 / 148 | (7) 128 / 128; 2 / 5 |
| 3 | 10 | 11 | 5 | 2 | 2 | 60 / 120 | (8) 60 / 104; 4 / 3 |

Success counts are of 20 (10 seeds × 2 tasks). "Earlier" needs ≥ 5 pairs, a paired median ≤ 85 % of the residual's, and earlier in more than twice as many pairs as later.

Verdict: **residual suffices**

Figure: `fig_closed.png`.
