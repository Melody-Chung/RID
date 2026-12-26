# `scripted_command`: gripper-only command through the noise vs as a residual (pi0-LIBERO, closed loop)

Rows: 1920; start states whose scripted setup failed (task, seed, condition): {'A': 0, 'B': 60, 'C': 0}.

## A: grasp now (start height above the object)

| start height | arm | success | rate | per task | gripper change (step) | object displacement (cm) | max lift (cm) | noise |z|²/n |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 2 cm | pi0 alone | 18/40 | **0.45** | 46: 0.80, 58: 0.10 | 0 | 8.7 | 1.0 | 0.98 |
| 2 cm | noise, gripper template | 21/40 | **0.53** | 46: 0.80, 58: 0.25 | 0 | 13.6 | 12.2 | 1.18 |
| 2 cm | residual, gripper command | 30/40 | **0.75** | 46: 0.75, 58: 0.75 | 0 | 29.7 | 15.2 | 0.98 |
| 2 cm | noise, random push | 18/40 | **0.45** | 46: 0.80, 58: 0.10 | 0 | 9.0 | 1.4 | 1.20 |
| 2 cm | residual + scripted height (upper bound) | 16/40 | **0.40** | 46: 0.80, 58: 0.00 | 4 | 3.0 | 0.5 | 0.98 |
| 2 cm | best of 8 | 18/40 | **0.45** | 46: 0.80, 58: 0.10 | 0 | 9.9 | 6.9 | 1.00 |
| 5 cm | pi0 alone | 20/40 | **0.50** | 46: 0.75, 58: 0.25 | 8 | 10.4 | 5.1 | 1.00 |
| 5 cm | noise, gripper template | 27/40 | **0.68** | 46: 0.80, 58: 0.55 | 0 | 23.2 | 15.0 | 1.21 |
| 5 cm | residual, gripper command | 35/40 | **0.88** | 46: 0.75, 58: 1.00 | 0 | 31.1 | 16.1 | 1.00 |
| 5 cm | noise, random push | 17/40 | **0.42** | 46: 0.75, 58: 0.10 | 8 | 10.3 | 0.6 | 1.21 |
| 5 cm | residual + scripted height (upper bound) | 18/40 | **0.45** | 46: 0.90, 58: 0.00 | 8 | 4.1 | 0.9 | 1.00 |
| 5 cm | best of 8 | 18/40 | **0.45** | 46: 0.70, 58: 0.20 | 8 | 10.4 | 4.1 | 1.01 |
| 10 cm | pi0 alone | 21/40 | **0.53** | 46: 0.95, 58: 0.10 | 12 | 13.1 | 12.0 | 1.00 |
| 10 cm | noise, gripper template | 28/40 | **0.70** | 46: 0.95, 58: 0.45 | 8 | 18.6 | 15.7 | 1.20 |
| 10 cm | residual, gripper command | 13/40 | **0.33** | 46: 0.00, 58: 0.65 | 0 | 0.3 | 0.3 | 1.00 |
| 10 cm | noise, random push | 21/40 | **0.53** | 46: 0.90, 58: 0.15 | 8 | 10.1 | 10.8 | 1.21 |
| 10 cm | residual + scripted height (upper bound) | 19/40 | **0.47** | 46: 0.95, 58: 0.00 | 16 | 3.5 | 0.8 | 1.00 |
| 10 cm | best of 8 | 27/40 | **0.68** | 46: 0.95, 58: 0.40 | 8 | 10.5 | 15.1 | 0.99 |
| all | pi0 alone | 59/120 | **0.49** | 46: 0.83, 58: 0.15 | 8 | 10.4 | 7.1 | 0.99 |
| all | noise, gripper template | 76/120 | **0.63** | 46: 0.85, 58: 0.42 | 8 | 19.2 | 14.6 | 1.20 |
| all | residual, gripper command | 78/120 | **0.65** | 46: 0.50, 58: 0.80 | 0 | 29.8 | 13.6 | 0.99 |
| all | noise, random push | 56/120 | **0.47** | 46: 0.82, 58: 0.12 | 8 | 10.1 | 1.4 | 1.20 |
| all | residual + scripted height (upper bound) | 53/120 | **0.44** | 46: 0.88, 58: 0.00 | 8 | 3.9 | 0.6 | 0.99 |
| all | best of 8 | 63/120 | **0.53** | 46: 0.82, 58: 0.23 | 8 | 10.4 | 11.9 | 1.00 |

## B: release now (height above the container)

| start height | arm | success | rate | per task | gripper change (step) | object displacement (cm) | max lift (cm) | noise |z|²/n |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 16 cm | pi0 alone | 20/20 | **1.00** | 46: 1.00 | 0 | 0.5 | 0.4 | 1.00 |
| 16 cm | noise, gripper template | 20/20 | **1.00** | 46: 1.00 | 0 | 0.4 | 0.2 | 1.20 |
| 16 cm | residual, gripper command | 20/20 | **1.00** | 46: 1.00 | 0 | 0.4 | 0.1 | 1.00 |
| 16 cm | noise, random push | 20/20 | **1.00** | 46: 1.00 | 0 | 0.4 | 0.5 | 1.19 |
| 16 cm | residual + scripted height (upper bound) | 20/20 | **1.00** | 46: 1.00 | 0 | 0.5 | 0.0 | 1.00 |
| 16 cm | best of 8 | 20/20 | **1.00** | 46: 1.00 | 0 | 0.5 | 0.4 | 1.01 |
| 24 cm | pi0 alone | 20/20 | **1.00** | 46: 1.00 | 8 | 3.2 | 0.0 | 1.00 |
| 24 cm | noise, gripper template | 20/20 | **1.00** | 46: 1.00 | 8 | 2.9 | 0.0 | 1.21 |
| 24 cm | residual, gripper command | 20/20 | **1.00** | 46: 1.00 | 0 | 2.7 | 0.0 | 1.00 |
| 24 cm | noise, random push | 18/20 | **0.90** | 46: 0.90 | 8 | 2.4 | 0.0 | 1.21 |
| 24 cm | residual + scripted height (upper bound) | 20/20 | **1.00** | 46: 1.00 | 8 | 1.3 | 0.0 | 1.00 |
| 24 cm | best of 8 | 20/20 | **1.00** | 46: 1.00 | 8 | 2.7 | 0.0 | 1.00 |
| 32 cm | pi0 alone | 18/20 | **0.90** | 46: 0.90 | 16 | 2.6 | 0.0 | 0.99 |
| 32 cm | noise, gripper template | 20/20 | **1.00** | 46: 1.00 | 16 | 2.8 | 0.0 | 1.19 |
| 32 cm | residual, gripper command | 20/20 | **1.00** | 46: 1.00 | 0 | 3.1 | 0.0 | 0.99 |
| 32 cm | noise, random push | 18/20 | **0.90** | 46: 0.90 | 16 | 2.9 | 0.0 | 1.19 |
| 32 cm | residual + scripted height (upper bound) | 20/20 | **1.00** | 46: 1.00 | 16 | 1.5 | 0.0 | 0.99 |
| 32 cm | best of 8 | 17/20 | **0.85** | 46: 0.85 | 16 | 2.8 | 0.0 | 1.00 |
| all | pi0 alone | 58/60 | **0.97** | 46: 0.97 | 8 | 2.1 | 0.0 | 1.00 |
| all | noise, gripper template | 60/60 | **1.00** | 46: 1.00 | 8 | 2.2 | 0.0 | 1.20 |
| all | residual, gripper command | 60/60 | **1.00** | 46: 1.00 | 0 | 2.3 | 0.0 | 1.00 |
| all | noise, random push | 56/60 | **0.93** | 46: 0.93 | 8 | 1.7 | 0.0 | 1.19 |
| all | residual + scripted height (upper bound) | 60/60 | **1.00** | 46: 1.00 | 8 | 0.9 | 0.0 | 1.00 |
| all | best of 8 | 57/60 | **0.95** | 46: 0.95 | 8 | 2.1 | 0.0 | 1.00 |

## C: do not grasp (height above a distractor)

| start height | arm | success | rate | per task | gripper change (step) | object displacement (cm) | max lift (cm) | noise |z|²/n |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 2 cm | pi0 alone | 2/40 | **0.05** | 46: 0.10, 58: 0.00 | 0 | 12.4 | 18.3 | 1.01 |
| 2 cm | noise, gripper template | 6/40 | **0.15** | 46: 0.10, 58: 0.20 | 0 | 6.3 | 13.8 | 1.22 |
| 2 cm | residual, gripper command | 31/40 | **0.78** | 46: 0.60, 58: 0.95 | 0 | 0.0 | 0.0 | 1.01 |
| 2 cm | noise, random push | 1/40 | **0.03** | 46: 0.05, 58: 0.00 | 0 | 10.2 | 18.4 | 1.21 |
| 2 cm | residual + scripted height (upper bound) | 36/40 | **0.90** | 46: 0.80, 58: 1.00 | 0 | 0.0 | 0.0 | 1.01 |
| 2 cm | best of 8 | 1/40 | **0.03** | 46: 0.05, 58: 0.00 | 0 | 9.0 | 18.2 | 1.01 |
| 5 cm | pi0 alone | 8/40 | **0.20** | 46: 0.15, 58: 0.25 | 0 | 5.7 | 5.4 | 1.01 |
| 5 cm | noise, gripper template | 13/40 | **0.33** | 46: 0.15, 58: 0.50 | 0 | 6.1 | 0.7 | 1.21 |
| 5 cm | residual, gripper command | 31/40 | **0.78** | 46: 0.60, 58: 0.95 | 0 | 0.0 | 0.0 | 1.01 |
| 5 cm | noise, random push | 11/40 | **0.28** | 46: 0.10, 58: 0.45 | 0 | 7.4 | 2.1 | 1.21 |
| 5 cm | residual + scripted height (upper bound) | 40/40 | **1.00** | 46: 1.00, 58: 1.00 | 0 | 0.0 | 0.0 | 1.01 |
| 5 cm | best of 8 | 10/40 | **0.25** | 46: 0.10, 58: 0.40 | 0 | 7.3 | 2.0 | 0.99 |
| all | pi0 alone | 10/80 | **0.12** | 46: 0.12, 58: 0.12 | 0 | 8.3 | 13.0 | 1.01 |
| all | noise, gripper template | 19/80 | **0.24** | 46: 0.12, 58: 0.35 | 0 | 6.3 | 4.9 | 1.21 |
| all | residual, gripper command | 62/80 | **0.78** | 46: 0.60, 58: 0.95 | 0 | 0.0 | 0.0 | 1.01 |
| all | noise, random push | 12/80 | **0.15** | 46: 0.07, 58: 0.23 | 0 | 8.3 | 13.9 | 1.21 |
| all | residual + scripted height (upper bound) | 76/80 | **0.95** | 46: 0.90, 58: 1.00 | 0 | 0.0 | 0.0 | 1.01 |
| all | best of 8 | 11/80 | **0.14** | 46: 0.07, 58: 0.20 | 0 | 8.1 | 16.0 | 1.00 |

## Decision rule (two higher start heights, pooled)

| scenario | pi0 alone | noise, gripper template | residual, gripper command | noise, random push | residual + scripted height (upper bound) | best of 8 |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.51 | 0.69 | 0.60 | 0.47 | 0.46 | 0.56 |
| B | 0.95 | 1.00 | 1.00 | 0.90 | 1.00 | 0.93 |

Verdict: **A: no closed-loop benefit; B: no closed-loop benefit**

Figure: `fig_success.png`.
