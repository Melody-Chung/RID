# frs_vs_residual stage 2: distilling steered rollouts into a noise policy vs a residual policy

Learners: per task, ridge regression on pi0.5's pooled prefix features + robot state, trained on the successful steered episodes of seeds 100-119 (oracle commander). Evaluation: no commander, held-out seeds 120-129, normal start and a scripted pre-move (perturbed start). Comparisons are paired on the (task, seed) pairs where both arms ran.

## Training data (FRS rollouts as in stage 1)

| task | FRS successes (of 20) | chunks | steered | CV R^2 noise | CV R^2 residual 0-5 | CV R^2 residual 0-2 | noise policy mean abs(z)^2/n |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 | 13 | 391 | 0.43 | 0.25 | 0.36 | 0.36 | 0.57 |
| 13 | 11 | 383 | 0.52 | 0.39 | 0.52 | 0.52 | 0.79 |
| 14 | 16 | 361 | 0.62 | 0.40 | 0.54 | 0.54 | 1.03 |
| 18 | 0 | - | - | - | - | - | - (not trained, < 3 successes) |
| 19 | 4 | 144 | 0.45 | 0.32 | 0.51 | 0.51 | 0.73 |
| 36 | 4 | 123 | 0.71 | 0.31 | 0.45 | 0.45 | 1.07 |
| 49 | 8 | 397 | 0.54 | 0.44 | 0.50 | 0.50 | 1.00 |
| 52 | 1 | - | - | - | - | - | - (not trained, < 3 successes) |
| 53 | 0 | - | - | - | - | - | - (not trained, < 3 successes) |
| 56 | 20 | 402 | 0.50 | 0.46 | 0.76 | 0.76 | 1.00 |
| 58 | 10 | 398 | 0.66 | 0.57 | 0.60 | 0.60 | 1.40 |
| 59 | 20 | 363 | 0.52 | 0.52 | 0.83 | 0.83 | 1.23 |
| 60 | 20 | 503 | 0.66 | 0.49 | 0.64 | 0.65 | 1.21 |
| 62 | 11 | 488 | 0.60 | 0.45 | 0.55 | 0.55 | 0.90 |
| 65 | 2 | - | - | - | - | - | - (not trained, < 3 successes) |
| 71 | 5 | 113 | 0.81 | 0.47 | 0.41 | 0.41 | 1.39 |

## Normal start

| arm | n | rate | base on the same episodes | abs(z)^2/n | task 12 | task 13 | task 14 | task 19 | task 36 | task 49 | task 56 | task 58 | task 59 | task 60 | task 62 | task 71 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pi0.5 alone | 120 | **0.30** | 0.30 | 0.99 | 0.50 | 0.00 | 0.30 | 1.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.30 | 0.50 | 0.00 | 0.00 |
| noise policy (DSBC, our FRS) | 120 | **0.58** | 0.30 | 1.67 | 0.90 | 0.60 | 0.90 | 0.30 | 0.70 | 0.50 | 1.00 | 0.30 | 1.00 | 0.80 | 0.00 | 0.00 |
| residual policy, dims 0-5 | 120 | **0.61** | 0.30 | 0.99 | 0.80 | 0.80 | 1.00 | 0.00 | 0.20 | 0.40 | 1.00 | 0.50 | 1.00 | 1.00 | 0.50 | 0.10 |
| residual policy, translation only | 120 | **0.68** | 0.30 | 0.99 | 0.50 | 0.80 | 0.90 | 0.20 | 0.30 | 0.60 | 1.00 | 0.90 | 1.00 | 1.00 | 0.70 | 0.20 |

| comparison | n | rates | difference | CI | episodes +/- | p |
|---|---:|---|---:|---|---|---:|
| dsbc-base | 120 | 0.58 vs 0.30 | +0.283 | [+0.18, +0.39] | 41/7 | 0.000 |
| rbc-base | 120 | 0.61 vs 0.30 | +0.308 | [+0.20, +0.42] | 47/10 | 0.000 |
| rbc_tr-base | 120 | 0.68 vs 0.30 | +0.375 | [+0.26, +0.49] | 58/13 | 0.000 |
| dsbc-rbc | 120 | 0.58 vs 0.61 | -0.025 | [-0.12, +0.07] | 18/21 | 0.749 |
| dsbc-rbc_tr | 120 | 0.58 vs 0.68 | -0.092 | [-0.20, +0.01] | 16/27 | 0.126 |

## Perturbed start (6 cm pre-move)

| arm | n | rate | base on the same episodes | abs(z)^2/n | task 12 | task 13 | task 14 | task 19 | task 36 | task 49 | task 56 | task 58 | task 59 | task 60 | task 62 | task 71 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pi0.5 alone | 120 | **0.34** | 0.34 | 0.99 | 0.50 | 0.20 | 0.60 | 0.80 | 0.10 | 0.10 | 0.90 | 0.00 | 0.40 | 0.50 | 0.00 | 0.00 |
| noise policy (DSBC, our FRS) | 120 | **0.41** | 0.34 | 1.54 | 0.60 | 0.80 | 0.80 | 0.20 | 0.30 | 0.20 | 0.60 | 0.00 | 0.60 | 0.60 | 0.00 | 0.20 |
| residual policy, dims 0-5 | 120 | **0.54** | 0.34 | 0.99 | 0.60 | 1.00 | 0.60 | 0.30 | 0.20 | 0.80 | 0.50 | 0.40 | 0.60 | 0.80 | 0.50 | 0.20 |
| residual policy, translation only | 120 | **0.50** | 0.34 | 0.99 | 0.60 | 0.60 | 0.60 | 0.30 | 0.20 | 0.40 | 0.50 | 0.70 | 0.60 | 0.90 | 0.40 | 0.20 |

| comparison | n | rates | difference | CI | episodes +/- | p |
|---|---:|---|---:|---|---|---:|
| dsbc-base | 120 | 0.41 vs 0.34 | +0.067 | [-0.03, +0.16] | 22/14 | 0.243 |
| rbc-base | 120 | 0.54 vs 0.34 | +0.200 | [+0.08, +0.32] | 39/15 | 0.001 |
| rbc_tr-base | 120 | 0.50 vs 0.34 | +0.158 | [+0.04, +0.28] | 36/17 | 0.013 |
| dsbc-rbc | 120 | 0.41 vs 0.54 | -0.133 | [-0.23, -0.04] | 10/26 | 0.011 |
| dsbc-rbc_tr | 120 | 0.41 vs 0.50 | -0.092 | [-0.20, +0.01] | 15/26 | 0.117 |

## Decision rule

- DSBC reproduced (dsbc >= base + 10 on held-out seeds): YES (0.58 vs 0.30, n = 120)
- noise space matters (dsbc >= best residual + 10, gap not smaller when perturbed): NO (gap -0.09 normal, -0.13 perturbed)
- noise space does not matter (best residual within 5 of dsbc on both): NO

Sanity: stage-1 FRS and the stage-2 data collection (same seeds 100-109, same noise stream) agree on 0.97 of 160 episodes.
Sanity: stage-1 `frs_paper` and stage-2 `frs_paper_rec` agree on 1.00 of 60 episodes.
Sanity: stage-1 `map_lam` and stage-2 `map_lam_rec` agree on 1.00 of 50 episodes.
