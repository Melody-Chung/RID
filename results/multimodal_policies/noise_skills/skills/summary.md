# `noise_skills`: a library of noise skills against a fixed action residual (D3IL Avoiding)

Policies: flow_s0_k2, flow_s1_k2, flow_s2_k2 (2,000 training steps). 150 paired episodes per arm and policy: right after the hand has passed a row (row 1: at the start) it is told to take the neighbouring gap of the next row. Every arm has one fixed setting per row and direction, the same at every state. Main metric: commanded gap taken and goal reached without a collision. In brackets: each training.

## All arms

| arm | **all rows** | row 1 | row 2 | row 3 | moved the commanded way | collisions | distance of the first steered chunk from the policy's own chunks (cm) | peak hand speed (cm / step) | noise size z²/n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| policy alone | 0.00 (0.00 / 0.00 / 0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 (0.00 / 0.00 / 0.00) | 0.09 | 1.6 | 0.96 |
| ordinary noise, held | 0.24 (0.18 / 0.25 / 0.29) | 0.39 | 0.15 | 0.17 | 0.27 | 0.10 (0.12 / 0.07 / 0.12) | 0.10 | 1.6 | 0.97 |
| noise skill, B4 mean and sd only | 0.36 (0.36 / 0.33 / 0.39) | 0.62 | 0.20 | 0.26 | 0.41 | 0.10 (0.07 / 0.09 / 0.13) | 0.11 | 1.6 | 0.96 |
| **noise skill, refined** | 0.46 (0.48 / 0.45 / 0.46) | 0.79 | 0.28 | 0.32 | 0.52 | 0.11 (0.07 / 0.11 / 0.14) | 0.12 | 1.6 | 1.01 |
| noise skill, one per direction for all rows | 0.45 (0.48 / 0.43 / 0.43) | 0.80 | 0.27 | 0.28 | 0.51 | 0.12 (0.09 / 0.12 / 0.14) | 0.11 | 1.6 | 1.02 |
| noise skill, first 5 steps only | 0.40 (0.39 / 0.40 / 0.43) | 0.75 | 0.26 | 0.20 | 0.46 | 0.08 (0.09 / 0.10 / 0.05) | 0.12 | 1.6 | 1.01 |
| shared direction, fixed push | 0.46 (0.46 / 0.43 / 0.50) | 0.85 | 0.21 | 0.33 | 0.54 | 0.14 (0.10 / 0.15 / 0.17) | 0.13 | 1.6 | 1.07 |
| skill mean turned to a random direction | 0.23 (0.17 / 0.23 / 0.28) | 0.42 | 0.11 | 0.15 | 0.25 | 0.09 (0.11 / 0.08 / 0.07) | 0.10 | 1.6 | 1.00 |
| **fixed residual, held** | 0.44 (0.39 / 0.48 / 0.45) | 0.73 | 0.32 | 0.27 | 0.61 | 0.34 (0.35 / 0.31 / 0.38) | 0.70 | 1.7 | 0.96 |
| fixed residual, first 5 steps only | 0.59 (0.55 / 0.59 / 0.63) | 0.93 | 0.49 | 0.35 | 0.76 | 0.19 (0.15 / 0.20 / 0.21) | 1.82 | 1.8 | 0.96 |
| residual as large as the skill's effect | 0.10 (0.16 / 0.07 / 0.08) | 0.23 | 0.01 | 0.07 | 0.13 | 0.18 (0.26 / 0.13 / 0.14) | 0.20 | 1.5 | 0.96 |
| feedback controller (reference; knows the gap) | 0.83 (0.86 / 0.79 / 0.84) | 0.73 | 0.81 | 0.95 | 0.98 | 0.17 (0.14 / 0.21 / 0.16) | 1.84 | 2.5 | 0.96 |

Medians for the last three columns. The policy's own chunks are 0.11 cm from each other (nearest neighbour).

Collisions per row:

| arm | row 1 | row 2 | row 3 |
|---|---:|---:|---:|
| ordinary noise, held | 0.11 | 0.09 | 0.10 |
| **noise skill, refined** | 0.09 | 0.10 | 0.14 |
| noise skill, one per direction for all rows | 0.07 | 0.13 | 0.16 |
| **fixed residual, held** | 0.08 | 0.53 | 0.43 |
| fixed residual, first 5 steps only | 0.03 | 0.21 | 0.32 |
| feedback controller (reference; knows the gap) | 0.27 | 0.19 | 0.05 |

## Paired differences, points (95 % interval over seed × stream) [each training]

| comparison | commanded gap and goal | collisions |
|---|---|---|
| skill − res_hold | +2 (-3 to +8) [+9 / -3 / +1] | -24 (-28 to -19) [-27 / -19 / -24] |
| skill − res_once | -13 (-19 to -7) [-7 / -13 / -17] | -8 (-12 to -4) [-8 / -9 / -7] |
| skill_once − res_once | -19 (-24 to -13) [-17 / -19 / -21] | -11 (-15 to -7) [-6 / -10 / -17] |
| skill − res_match | +36 (+31 to +41) [+32 / +39 / +38] | -7 (-12 to -2) [-19 / -2 / +0] |
| skill − fresh | +23 (+19 to +26) [+30 / +21 / +17] | +1 (-3 to +5) [-5 / +5 / +2] |
| skill − random | +24 (+19 to +28) [+31 / +23 / +18] | +2 (-2 to +6) [-3 / +3 / +7] |
| skill − skill_b4 | +10 (+7 to +14) [+12 / +12 / +7] | +1 (-2 to +5) [+1 / +3 / +1] |
| skill_b4 − fresh | +12 (+9 to +16) [+18 / +9 / +10] | -1 (-4 to +2) [-5 / +2 / +1] |
| skill − skill_all | +2 (-2 to +5) [+0 / +2 / +3] | -1 (-4 to +3) [-2 / -1 / +0] |
| skill − push | +0 (-5 to +5) [+2 / +2 / -4] | -3 (-8 to +1) [-3 / -4 / -3] |
| skill_all − res_hold | +1 (-5 to +6) [+9 / -5 / -1] | -23 (-28 to -18) [-25 / -19 / -24] |
| skill − ctrl | -36 (-42 to -31) [-38 / -33 / -38] | -6 (-11 to -2) [-7 / -10 / -2] |

| `skill` − `res_hold` by row | commanded gap and goal | collisions |
|---|---|---|
| row 1 | +7 (-3 to +16) [+14 / +2 / +4] | +1 (-6 to +7) [-2 / +6 / -2] |
| row 2 | -4 (-13 to +5) [+0 / -6 / -6] | -43 (-51 to -34) [-52 / -42 / -34] |
| row 3 | +5 (-5 to +15) [+12 / -4 / +6] | -29 (-38 to -19) [-28 / -22 / -36] |

**By the rule of section 5: no advantage in success.**

| does the skill work on a row? (≥ 0.60 and ≥ 20 points above ordinary noise) | skill | ordinary noise | works |
|---|---:|---:|---|
| row 1 | 0.79 | 0.39 | **yes** |
| row 2 | 0.28 | 0.15 | **no** |
| row 3 | 0.32 | 0.17 | **no** |

## By row and direction

| command | test episodes (all trainings) | ordinary noise | skill, B4 statistics | skill, refined | residual, held | B4 noises behind the skill (each training) | residual set to (cm per step) | skill's own effect, cm per step |
|---|---:|---:|---:|---:|---:|---|---|---|
| row 1 up (−x) | 77 | 0.36 | 0.61 | 0.74 | 0.52 | 39 / 43 / 42 | 0.3 / 0.3 / 0.3 | 0.14 / 0.11 / 0.16 |
| row 1 down (+x) | 73 | 0.42 | 0.63 | 0.85 | 0.95 | 62 / 58 / 62 | 0.6 / 0.6 / 0.6 | 0.20 / 0.15 / 0.12 |
| row 2 up (−x) | 47 | 0.23 | 0.30 | 0.38 | 0.19 | 37 / 30 / 20 | 2.5 / 0.6 / 0.3 | 0.28 / 0.13 / 0.16 |
| row 2 down (+x) | 103 | 0.11 | 0.16 | 0.23 | 0.38 | 15 / 29 / 68 | 0.9 / 0.6 / 0.6 | 0.08 / 0.15 / 0.08 |
| row 3 up (−x) | 81 | 0.20 | 0.31 | 0.36 | 0.21 | 175 / 31 / 33 | 0.3 / 0.9 / 0.6 | 0.39 / 0.12 / 0.21 |
| row 3 down (+x) | 69 | 0.14 | 0.20 | 0.28 | 0.35 | 98 / 115 / 213 | 0.6 / 0.3 / 0.6 | 0.12 / 0.11 / 0.14 |

Success of the sampled noises during refinement (calibration states):

| command | round 1 | round 2 | round 3 |
|---|---:|---:|---:|
| row 1 up (−x) | 0.64 | 0.72 | 0.70 |
| row 1 down (+x) | 0.64 | 0.76 | 0.82 |
| row 2 up (−x) | 0.23 | 0.34 | 0.43 |
| row 2 down (+x) | 0.12 | 0.13 | 0.16 |
| row 3 up (−x) | 0.14 | 0.18 | 0.23 |
| row 3 down (+x) | 0.21 | 0.29 | 0.31 |

## Are the skills alike?

Cosine between skill means, mean over trainings (opposite directions should be negative):

| | row 1 up (−x) | row 1 down (+x) | row 2 up (−x) | row 2 down (+x) | row 3 up (−x) | row 3 down (+x) |
|---|---:|---:|---:|---:|---:|---:|
| row 1 up (−x) | +1.00 | -0.03 | +0.45 | -0.29 | +0.28 | -0.11 |
| row 1 down (+x) | -0.03 | +1.00 | -0.09 | +0.19 | -0.02 | +0.08 |
| row 2 up (−x) | +0.45 | -0.09 | +1.00 | -0.36 | +0.47 | -0.24 |
| row 2 down (+x) | -0.29 | +0.19 | -0.36 | +1.00 | -0.23 | +0.32 |
| row 3 up (−x) | +0.28 | -0.02 | +0.47 | -0.23 | +1.00 | -0.39 |
| row 3 down (+x) | -0.11 | +0.08 | -0.24 | +0.32 | -0.39 | +1.00 |

## Sanity

- reference episodes run twice: same route and outcome in 1.00, 1.00, 1.00; largest path difference 0.2, 0.2, 0.5 mm
- policy alone, success of the base episodes: 0.95, 0.92, 0.92

![](fig_arms.png)

![](fig_skills.png)

![](fig_paths.png)
