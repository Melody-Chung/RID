# `noise_skills` (map): at a decision point, does the noise say which gap the policy takes, and is that the same noise at every state?

Policies: flow_s0_k2, flow_s1_k2, flow_s2_k2 (`avoiding`, 2,000 training steps). At the step where the hand passes a row (row 1: the start) the policy re-plans with each of 128 noises; outcome = gap of the next row. `one`: that noise for the first chunk only (5 steps). `held`: the same noise at every re-plan until the row is passed. Values: mean over the 3 trainings (each training in brackets).

## Does the noise decide the gap?

| next row | noise used | states per policy | second way (1 − share of the most frequent gap) | sd of the crossing x (cm) | crossing x explained by the noise (cross-validated R²) | gap predicted from the noise (cross-validated) | … always guessing the most frequent gap | collisions | share of the first noise against later re-plans |
|---|---|---:|---|---|---|---|---|---|---|
| row 1 | one | 1 | 0.26 (0.24 / 0.27 / 0.28) | 7.55 (7.33 / 7.75 / 7.57) | 0.31 (0.30 / 0.33 / 0.30) | 0.83 (0.84 / 0.80 / 0.84) | 0.74 (0.76 / 0.73 / 0.72) | 0.15 (0.30 / 0.03 / 0.12) | 0.45 (0.43 / 0.43 / 0.50) |
| row 1 | held | 1 | 0.40 (0.38 / 0.41 / 0.40) | 9.67 (9.47 / 9.52 / 10.04) | 0.50 (0.49 / 0.54 / 0.47) | 0.80 (0.78 / 0.82 / 0.80) | 0.60 (0.62 / 0.59 / 0.60) | 0.03 (0.02 / 0.04 / 0.04) | – |
| row 2 | one | 6 | 0.10 (0.07 / 0.08 / 0.14) | 3.30 (3.05 / 3.27 / 3.58) | 0.28 (0.21 / 0.24 / 0.39) | 0.95 (0.96 / 0.94 / 0.94) | 0.90 (0.93 / 0.92 / 0.86) | 0.09 (0.18 / 0.08 / 0.01) | 0.64 (0.67 / 0.61 / 0.65) |
| row 2 | held | 6 | 0.10 (0.07 / 0.08 / 0.13) | 4.30 (3.98 / 4.27 / 4.65) | 0.52 (0.40 / 0.60 / 0.55) | 0.94 (0.96 / 0.94 / 0.93) | 0.90 (0.93 / 0.92 / 0.87) | 0.12 (0.12 / 0.15 / 0.09) | – |
| row 3 | one | 6 | 0.23 (0.28 / 0.15 / 0.26) | 7.58 (9.81 / 4.29 / 8.63) | 0.34 (0.51 / 0.19 / 0.33) | 0.86 (0.84 / 0.91 / 0.84) | 0.77 (0.72 / 0.85 / 0.74) | 0.02 (0.01 / 0.01 / 0.04) | 0.55 (0.62 / 0.43 / 0.62) |
| row 3 | held | 6 | 0.31 (0.38 / 0.20 / 0.33) | 8.64 (10.67 / 6.01 / 9.22) | 0.50 (0.53 / 0.46 / 0.51) | 0.85 (0.81 / 0.87 / 0.85) | 0.69 (0.62 / 0.80 / 0.67) | 0.05 (0.07 / 0.05 / 0.04) | – |

## Is the direction shared?

Direction of a state = cov(noise, crossing x). Cosine 0 = unrelated. Correlations are measured on states that were not used for the direction.

| next row | noise used | cosine between states of the row | cosine with states of other rows | cosine with `avoiding`'s open-loop x direction | cosine with "x entry of every noise row" | correlation with the crossing x: direction from the other states of the row | … from the other rows | … `avoiding`'s direction | … x entry of every row |
|---|---|---|---|---|---|---|---|---|---|
| row 1 | one | nan (nan / nan / nan) | 0.47 (0.51 / 0.42 / 0.46) | 0.53 (0.56 / 0.55 / 0.48) | 0.80 (0.82 / 0.80 / 0.77) | nan (nan / nan / nan) | 0.52 (0.50 / 0.54 / 0.51) | 0.45 (0.46 / 0.46 / 0.42) | 0.63 (0.64 / 0.63 / 0.63) |
| row 1 | held | nan (nan / nan / nan) | 0.69 (0.71 / 0.67 / 0.69) | 0.63 (0.66 / 0.64 / 0.60) | 0.84 (0.84 / 0.82 / 0.86) | nan (nan / nan / nan) | 0.74 (0.75 / 0.71 / 0.75) | 0.64 (0.66 / 0.65 / 0.62) | 0.79 (0.79 / 0.79 / 0.81) |
| row 2 | one | 0.38 (0.41 / 0.39 / 0.35) | 0.44 (0.48 / 0.37 / 0.48) | 0.54 (0.54 / 0.54 / 0.54) | 0.59 (0.59 / 0.60 / 0.59) | 0.41 (0.41 / 0.42 / 0.41) | 0.48 (0.47 / 0.46 / 0.50) | 0.49 (0.47 / 0.49 / 0.51) | 0.50 (0.47 / 0.50 / 0.52) |
| row 2 | held | 0.55 (0.60 / 0.52 / 0.55) | 0.58 (0.63 / 0.56 / 0.55) | 0.63 (0.65 / 0.61 / 0.64) | 0.67 (0.66 / 0.66 / 0.70) | 0.58 (0.56 / 0.58 / 0.59) | 0.62 (0.59 / 0.63 / 0.64) | 0.64 (0.62 / 0.64 / 0.65) | 0.61 (0.58 / 0.61 / 0.65) |
| row 3 | one | 0.36 (0.46 / 0.13 / 0.48) | 0.42 (0.45 / 0.36 / 0.46) | 0.48 (0.47 / 0.44 / 0.52) | 0.56 (0.58 / 0.52 / 0.60) | 0.38 (0.46 / 0.22 / 0.47) | 0.47 (0.52 / 0.36 / 0.54) | 0.46 (0.51 / 0.37 / 0.51) | 0.48 (0.54 / 0.39 / 0.50) |
| row 3 | held | 0.42 (0.49 / 0.38 / 0.37) | 0.57 (0.60 / 0.55 / 0.54) | 0.52 (0.57 / 0.51 / 0.49) | 0.64 (0.64 / 0.61 / 0.65) | 0.44 (0.49 / 0.40 / 0.43) | 0.54 (0.55 / 0.51 / 0.55) | 0.52 (0.53 / 0.51 / 0.51) | 0.56 (0.57 / 0.53 / 0.58) |

Cosine of the mean direction between two trainings: 0.98, 0.97, 0.97.

## What happens to the gap along the shared direction?

Projection of the sampled noise on the shared direction (fitted on other states; row 1: on rows 2–3), in sigma. Gap shift is counted against the state's most frequent gap; "toward +x" is down in the figures. States of the 3 trainings pooled.

| next row | noise used | projection (sigma) | n | one or more gaps toward −x | same gap | one or more gaps toward +x | collisions |
|---|---|---|---:|---:|---:|---:|---:|
| row 1 | one | below -1.5 | 34 | 0.71 | 0.29 | 0.00 | 0.21 |
| row 1 | one | -1.5 to -0.5 | 98 | 0.45 | 0.55 | 0.00 | 0.17 |
| row 1 | one | -0.5 to 0.5 | 135 | 0.21 | 0.79 | 0.00 | 0.13 |
| row 1 | one | 0.5 to 1.5 | 88 | 0.05 | 0.95 | 0.00 | 0.16 |
| row 1 | one | above 1.5 | 29 | 0.00 | 1.00 | 0.00 | 0.07 |
| row 1 | held | below -1.5 | 26 | 1.00 | 0.00 | 0.00 | 0.08 |
| row 1 | held | -1.5 to -0.5 | 89 | 0.65 | 0.35 | 0.00 | 0.02 |
| row 1 | held | -0.5 to 0.5 | 107 | 0.36 | 0.64 | 0.00 | 0.04 |
| row 1 | held | 0.5 to 1.5 | 66 | 0.06 | 0.94 | 0.00 | 0.05 |
| row 1 | held | above 1.5 | 32 | 0.00 | 1.00 | 0.00 | 0.06 |
| row 2 | one | below -1.5 | 183 | 0.16 | 0.81 | 0.03 | 0.08 |
| row 2 | one | -1.5 to -0.5 | 582 | 0.06 | 0.91 | 0.03 | 0.10 |
| row 2 | one | -0.5 to 0.5 | 831 | 0.03 | 0.92 | 0.05 | 0.10 |
| row 2 | one | 0.5 to 1.5 | 527 | 0.01 | 0.91 | 0.09 | 0.07 |
| row 2 | one | above 1.5 | 179 | 0.02 | 0.89 | 0.09 | 0.06 |
| row 2 | held | below -1.5 | 190 | 0.17 | 0.79 | 0.04 | 0.09 |
| row 2 | held | -1.5 to -0.5 | 586 | 0.05 | 0.92 | 0.03 | 0.06 |
| row 2 | held | -0.5 to 0.5 | 771 | 0.03 | 0.91 | 0.06 | 0.10 |
| row 2 | held | 0.5 to 1.5 | 553 | 0.01 | 0.92 | 0.08 | 0.17 |
| row 2 | held | above 1.5 | 167 | 0.02 | 0.89 | 0.08 | 0.08 |
| row 3 | one | below -1.5 | 225 | 0.17 | 0.79 | 0.04 | 0.00 |
| row 3 | one | -1.5 to -0.5 | 593 | 0.15 | 0.79 | 0.06 | 0.00 |
| row 3 | one | -0.5 to 0.5 | 768 | 0.07 | 0.80 | 0.13 | 0.00 |
| row 3 | one | 0.5 to 1.5 | 494 | 0.04 | 0.74 | 0.21 | 0.00 |
| row 3 | one | above 1.5 | 182 | 0.01 | 0.66 | 0.33 | 0.00 |
| row 3 | held | below -1.5 | 203 | 0.20 | 0.71 | 0.08 | 0.00 |
| row 3 | held | -1.5 to -0.5 | 545 | 0.14 | 0.73 | 0.13 | 0.00 |
| row 3 | held | -0.5 to 0.5 | 806 | 0.12 | 0.69 | 0.19 | 0.00 |
| row 3 | held | 0.5 to 1.5 | 450 | 0.05 | 0.67 | 0.27 | 0.00 |
| row 3 | held | above 1.5 | 185 | 0.03 | 0.64 | 0.33 | 0.01 |

## Decision rule (ROADMAP section 4)

| next row | noise used | 1. correlation ≥ 0.5 | 2. beyond ±1.5 sigma, gap moved the pushed way ≥ 0.60 (n per training) | 3. extra collisions ≤ 0.10 | passes |
|---|---|---|---|---|---|
| row 1 | one | 0.52 (0.50 / 0.54 / 0.51) | 0.71 (0.67 / 0.73 / 0.73) (n 12 / 11 / 11) | -0.01 (-0.07 / 0.02 / 0.02) | **yes** |
| row 1 | held | 0.74 (0.75 / 0.71 / 0.75) | 1.00 (1.00 / 1.00 / 1.00) (n 8 / 8 / 10) | 0.03 (0.03 / 0.02 / 0.05) | **yes** |
| row 2 | one | 0.41 (0.41 / 0.42 / 0.41) | 0.18 (0.17 / 0.15 / 0.23) (n 77 / 92 / 78) | -0.02 (-0.07 / -0.01 / 0.02) | **no** |
| row 2 | held | 0.58 (0.56 / 0.58 / 0.59) | 0.20 (0.21 / 0.18 / 0.21) (n 73 / 84 / 76) | -0.03 (-0.00 / -0.10 / 0.00) | **no** |
| row 3 | one | 0.38 (0.46 / 0.22 / 0.47) | 0.41 (0.51 / 0.27 / 0.46) (n 84 / 64 / 85) | -0.02 (-0.01 / -0.01 / -0.04) | **no** |
| row 3 | held | 0.44 (0.49 / 0.40 / 0.43) | 0.43 (0.57 / 0.27 / 0.46) (n 77 / 64 / 90) | -0.05 (-0.07 / -0.05 / -0.03) | **no** |

## Sanity

- intervention state, largest difference between the episodes of one state (mm): 0.00, 0.00, 0.00
- episodes with a valid replay: 1.000, 1.000, 1.000; policy alone, success of the 60 base episodes: 0.93, 0.98, 0.93

![](fig_noise.png)

![](fig_dose.png)
