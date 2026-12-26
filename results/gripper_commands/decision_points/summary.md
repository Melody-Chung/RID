# `decision_points`: noise nudge vs action residual at pi0-LIBERO decision points

`jacobian` states: 41 decision points, 39 kept after re-decoding (13 motion, 26 gripper); two cases per state (A→B and B→A): 78 cases.

Checks: re-decoded vs saved samples max 0.888 (float16 noise); determinism 0.0; α = 0 returns the start sample (max 0.0).

Success = nearer the target mode's centre than the start mode's AND the 8-step action is within the 95th percentile of pi0's own nearest-sample distance (one of pi0's own actions).

## motion decisions (26 cases)

| arm | α | reached | on pi0's distribution | success | t (0 = start, 1 = target) | ‖Δa‖ | |z|²/n |
|---|---:|---:|---:|---:|---:|---:|---:|
| action residual | 0.1 | 0.00 | 1.00 | **0.00** | 0.10 | 0.09 | 1.00 |
| action residual | 0.2 | 0.00 | 1.00 | **0.00** | 0.20 | 0.18 | 1.00 |
| action residual | 0.35 | 0.00 | 1.00 | **0.00** | 0.35 | 0.31 | 1.00 |
| action residual | 0.5 | 0.54 | 1.00 | **0.54** | 0.50 | 0.45 | 1.00 |
| action residual | 0.75 | 1.00 | 0.92 | **0.92** | 0.75 | 0.67 | 1.00 |
| action residual | 1 | 1.00 | 0.81 | **0.81** | 1.00 | 0.90 | 1.00 |
| action residual | 1.5 | 1.00 | 0.62 | **0.62** | 1.50 | 1.35 | 1.00 |
| action residual | 2 | 1.00 | 0.19 | **0.19** | 2.00 | 1.80 | 1.00 |
| noise, our map | 0.1 | 0.27 | 1.00 | **0.27** | 0.28 | 0.29 | 1.01 |
| noise, our map | 0.2 | 0.65 | 1.00 | **0.65** | 0.65 | 0.59 | 1.04 |
| noise, our map | 0.35 | 0.77 | 0.96 | **0.73** | 1.23 | 1.06 | 1.14 |
| noise, our map | 0.5 | 0.96 | 0.73 | **0.69** | 1.52 | 1.54 | 1.28 |
| noise, our map | 0.75 | 1.00 | 0.38 | **0.38** | 1.95 | 1.90 | 1.72 |
| noise, our map | 1 | 1.00 | 0.31 | **0.31** | 2.25 | 2.21 | 2.11 |
| noise, our map | 1.5 | 1.00 | 0.12 | **0.12** | 2.57 | 2.50 | 3.01 |
| noise, our map | 2 | 1.00 | 0.00 | **0.00** | 3.22 | 2.97 | 4.07 |
| noise, state's Jacobian | 0.1 | 0.00 | 1.00 | **0.00** | 0.10 | 0.09 | 1.00 |
| noise, state's Jacobian | 0.2 | 0.00 | 1.00 | **0.00** | 0.20 | 0.19 | 1.00 |
| noise, state's Jacobian | 0.35 | 0.27 | 1.00 | **0.27** | 0.36 | 0.37 | 1.00 |
| noise, state's Jacobian | 0.5 | 0.65 | 1.00 | **0.65** | 0.53 | 0.55 | 1.00 |
| noise, state's Jacobian | 0.75 | 0.96 | 0.88 | **0.85** | 0.77 | 0.80 | 1.00 |
| noise, state's Jacobian | 1 | 1.00 | 0.81 | **0.81** | 1.02 | 1.01 | 1.00 |
| noise, state's Jacobian | 1.5 | 1.00 | 0.58 | **0.58** | 1.48 | 1.34 | 1.03 |
| noise, state's Jacobian | 2 | 1.00 | 0.42 | **0.42** | 1.70 | 1.75 | 1.09 |
| noise, random direction | 0.1 | 0.00 | 1.00 | **0.00** | 0.01 | 0.10 | 1.02 |
| noise, random direction | 0.2 | 0.04 | 1.00 | **0.04** | 0.02 | 0.21 | 1.04 |
| noise, random direction | 0.35 | 0.15 | 0.92 | **0.15** | 0.03 | 0.33 | 1.13 |
| noise, random direction | 0.5 | 0.19 | 0.88 | **0.15** | 0.05 | 0.47 | 1.31 |
| noise, random direction | 0.75 | 0.27 | 0.77 | **0.19** | 0.08 | 0.75 | 1.74 |
| noise, random direction | 1 | 0.38 | 0.46 | **0.23** | 0.11 | 0.95 | 2.14 |
| noise, random direction | 1.5 | 0.42 | 0.15 | **0.04** | 0.19 | 1.30 | 3.05 |
| noise, random direction | 2 | 0.42 | 0.15 | **0.04** | 0.24 | 1.53 | 4.11 |
| best of 16 samples | — | 1.00 | 0.96 | **0.96** | — | — | 1.00 |

## gripper decisions (52 cases)

| arm | α | reached | on pi0's distribution | success | t (0 = start, 1 = target) | ‖Δa‖ | |z|²/n |
|---|---:|---:|---:|---:|---:|---:|---:|
| action residual | 0.1 | 0.19 | 1.00 | **0.19** | 0.01 | 0.16 | 0.99 |
| action residual | 0.2 | 0.19 | 0.94 | **0.19** | 0.01 | 0.32 | 0.99 |
| action residual | 0.35 | 0.19 | 0.79 | **0.17** | 0.02 | 0.57 | 0.99 |
| action residual | 0.5 | 0.21 | 0.63 | **0.15** | 0.03 | 0.81 | 0.99 |
| action residual | 0.75 | 0.63 | 0.46 | **0.33** | 0.98 | 1.22 | 0.99 |
| action residual | 1 | 0.94 | 0.44 | **0.44** | 1.00 | 1.62 | 0.99 |
| action residual | 1.5 | 1.00 | 0.42 | **0.42** | 1.02 | 2.43 | 0.99 |
| action residual | 2 | 1.00 | 0.46 | **0.46** | 1.04 | 3.24 | 0.99 |
| noise, our map | 0.1 | 0.58 | 1.00 | **0.58** | 0.95 | 2.00 | 1.01 |
| noise, our map | 0.2 | 0.87 | 0.90 | **0.77** | 1.00 | 3.51 | 1.07 |
| noise, our map | 0.35 | 1.00 | 0.85 | **0.85** | 1.01 | 4.48 | 1.23 |
| noise, our map | 0.5 | 1.00 | 0.75 | **0.75** | 1.02 | 4.59 | 1.47 |
| noise, our map | 0.75 | 1.00 | 0.65 | **0.65** | 1.03 | 4.64 | 2.08 |
| noise, our map | 1 | 1.00 | 0.58 | **0.58** | 1.05 | 4.72 | 2.91 |
| noise, our map | 1.5 | 1.00 | 0.42 | **0.42** | 1.09 | 4.91 | 5.28 |
| noise, our map | 2 | 1.00 | 0.31 | **0.31** | 1.15 | 4.98 | 8.55 |
| noise, state's Jacobian | 0.1 | 0.06 | 1.00 | **0.06** | 0.00 | 0.03 | 0.99 |
| noise, state's Jacobian | 0.2 | 0.13 | 0.98 | **0.13** | 0.01 | 0.07 | 1.00 |
| noise, state's Jacobian | 0.35 | 0.25 | 0.94 | **0.19** | 0.01 | 0.13 | 1.01 |
| noise, state's Jacobian | 0.5 | 0.33 | 0.98 | **0.33** | 0.03 | 0.20 | 1.02 |
| noise, state's Jacobian | 0.75 | 0.38 | 0.87 | **0.33** | 0.04 | 0.43 | 1.03 |
| noise, state's Jacobian | 1 | 0.54 | 0.87 | **0.48** | 0.95 | 2.01 | 1.06 |
| noise, state's Jacobian | 1.5 | 0.63 | 0.77 | **0.50** | 1.00 | 2.86 | 1.13 |
| noise, state's Jacobian | 2 | 0.67 | 0.73 | **0.46** | 1.00 | 2.92 | 1.19 |
| noise, random direction | 0.1 | 0.06 | 0.96 | **0.06** | -0.00 | 0.07 | 1.01 |
| noise, random direction | 0.2 | 0.10 | 0.92 | **0.10** | 0.00 | 0.16 | 1.08 |
| noise, random direction | 0.35 | 0.21 | 0.92 | **0.19** | 0.00 | 1.19 | 1.25 |
| noise, random direction | 0.5 | 0.25 | 0.92 | **0.23** | 0.00 | 2.00 | 1.52 |
| noise, random direction | 0.75 | 0.31 | 0.79 | **0.23** | 0.01 | 2.68 | 2.12 |
| noise, random direction | 1 | 0.38 | 0.62 | **0.23** | 0.02 | 2.85 | 2.94 |
| noise, random direction | 1.5 | 0.42 | 0.23 | **0.12** | 0.03 | 3.57 | 5.33 |
| noise, random direction | 2 | 0.40 | 0.08 | **0.04** | 0.03 | 3.76 | 8.63 |
| best of 16 samples | — | 1.00 | 1.00 | **1.00** | — | — | 1.01 |

## all decisions (78 cases)

| arm | α | reached | on pi0's distribution | success | t (0 = start, 1 = target) | ‖Δa‖ | |z|²/n |
|---|---:|---:|---:|---:|---:|---:|---:|
| action residual | 0.1 | 0.13 | 1.00 | **0.13** | 0.01 | 0.12 | 0.99 |
| action residual | 0.2 | 0.13 | 0.96 | **0.13** | 0.03 | 0.24 | 0.99 |
| action residual | 0.35 | 0.13 | 0.86 | **0.12** | 0.05 | 0.42 | 0.99 |
| action residual | 0.5 | 0.32 | 0.76 | **0.28** | 0.08 | 0.60 | 0.99 |
| action residual | 0.75 | 0.76 | 0.62 | **0.53** | 0.75 | 0.89 | 0.99 |
| action residual | 1 | 0.96 | 0.56 | **0.56** | 1.00 | 1.19 | 0.99 |
| action residual | 1.5 | 1.00 | 0.49 | **0.49** | 1.04 | 1.79 | 0.99 |
| action residual | 2 | 1.00 | 0.37 | **0.37** | 1.07 | 2.38 | 0.99 |
| noise, our map | 0.1 | 0.47 | 1.00 | **0.47** | 0.39 | 0.33 | 1.01 |
| noise, our map | 0.2 | 0.79 | 0.94 | **0.73** | 0.99 | 2.00 | 1.06 |
| noise, our map | 0.35 | 0.92 | 0.88 | **0.81** | 1.02 | 3.48 | 1.21 |
| noise, our map | 0.5 | 0.99 | 0.74 | **0.73** | 1.03 | 3.94 | 1.46 |
| noise, our map | 0.75 | 1.00 | 0.56 | **0.56** | 1.06 | 4.20 | 2.02 |
| noise, our map | 1 | 1.00 | 0.49 | **0.49** | 1.10 | 4.48 | 2.78 |
| noise, our map | 1.5 | 1.00 | 0.32 | **0.32** | 1.19 | 4.54 | 5.00 |
| noise, our map | 2 | 1.00 | 0.21 | **0.21** | 1.27 | 4.68 | 8.12 |
| noise, state's Jacobian | 0.1 | 0.04 | 1.00 | **0.04** | 0.01 | 0.05 | 1.00 |
| noise, state's Jacobian | 0.2 | 0.09 | 0.99 | **0.09** | 0.01 | 0.10 | 1.00 |
| noise, state's Jacobian | 0.35 | 0.26 | 0.96 | **0.22** | 0.12 | 0.22 | 1.00 |
| noise, state's Jacobian | 0.5 | 0.44 | 0.99 | **0.44** | 0.45 | 0.35 | 1.01 |
| noise, state's Jacobian | 0.75 | 0.58 | 0.87 | **0.50** | 0.69 | 0.65 | 1.03 |
| noise, state's Jacobian | 1 | 0.69 | 0.85 | **0.59** | 0.96 | 1.87 | 1.04 |
| noise, state's Jacobian | 1.5 | 0.76 | 0.71 | **0.53** | 1.03 | 2.05 | 1.12 |
| noise, state's Jacobian | 2 | 0.78 | 0.63 | **0.45** | 1.05 | 2.56 | 1.15 |
| noise, random direction | 0.1 | 0.04 | 0.97 | **0.04** | 0.00 | 0.08 | 1.02 |
| noise, random direction | 0.2 | 0.08 | 0.95 | **0.08** | 0.00 | 0.18 | 1.07 |
| noise, random direction | 0.35 | 0.19 | 0.92 | **0.18** | 0.00 | 0.38 | 1.22 |
| noise, random direction | 0.5 | 0.23 | 0.91 | **0.21** | 0.00 | 0.59 | 1.46 |
| noise, random direction | 0.75 | 0.29 | 0.78 | **0.22** | 0.02 | 1.45 | 2.04 |
| noise, random direction | 1 | 0.38 | 0.56 | **0.23** | 0.03 | 2.04 | 2.76 |
| noise, random direction | 1.5 | 0.42 | 0.21 | **0.09** | 0.05 | 2.89 | 5.02 |
| noise, random direction | 2 | 0.41 | 0.10 | **0.04** | 0.07 | 3.38 | 8.18 |
| best of 16 samples | — | 1.00 | 0.99 | **0.99** | — | — | 1.01 |

## Reached results that are still one of pi0's own actions

| kind | action residual | noise, our map | noise, state's Jacobian | noise, random direction |
|---|---:|---:|---:|---:|
| motion | 0.68 | 0.47 | 0.73 | 0.45 |
| gripper | 0.54 | 0.66 | 0.83 | 0.56 |
| all | 0.59 | 0.60 | 0.78 | 0.53 |

## Decision rule (each arm at its own best strength)

| kind | best noise arm: success (α) | best residual: success (α) | random push at the noise arm's α | verdict |
|---|---:|---:|---:|---|
| motion | noise, state's Jacobian: 0.85 (0.75) | 0.92 (0.75) | 0.19 | same as residual (or no arm works) |
| gripper | noise, our map: 0.85 (0.35) | 0.46 (2) | 0.19 | noise wins |
| all | noise, our map: 0.81 (0.35) | 0.56 (1) | 0.18 | noise wins |

Fresh samples already in the target mode: 50 %.

Figures: `fig_alpha.png` (vs strength), `fig_matched.png` (at matched action change).
