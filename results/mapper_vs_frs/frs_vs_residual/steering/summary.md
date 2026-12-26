# `frs_vs_residual` stage 1: FRS vs a shrunk residual (pi0.5-LIBERO, oracle direction commands)

16 libero_90 tasks x 10 seeds (100-109), paired across arms: n = 160 episodes per arm. Blend factor lam = 0.530 (median FRS shrink, IQR 0.45-0.63, 11346 calibration chunks; `flow_inversion` on pi0 gave 0.656).

## Success

| arm | success | rate | first hold | knocked before hold | steered chunks | noise abs(z)^2/n | steps (successes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pi0.5 alone | 5/160 | **0.03** | 0.26 | 0.11 | 0 | 1.00 | 240 |
| reference executed (direct) | 60/160 | **0.38** | 0.76 | 0.51 | 22 | 1.00 | 138 |
| FRS (invert + decode) | 64/160 | **0.40** | 0.74 | 0.54 | 24 | 1.89 | 135 |
| shrunk residual (blend) | 57/160 | **0.36** | 0.72 | 0.54 | 27 | 1.00 | 128 |
| hybrid (blend far, FRS within 8 cm) | 61/160 | **0.38** | 0.74 | 0.54 | 28 | 1.17 | 130 |
| FRS as in the paper (rot 0, grip 0, chunk-averaged noise) | 56/160 | **0.35** | 0.70 | 0.53 | 33 | 1.71 | 125 |
| noise mapper, full offset | 63/160 | **0.39** | 0.80 | 0.46 | 21 | 3.25 | 128 |
| noise mapper, lam x offset (FRS strength) | 69/160 | **0.43** | 0.71 | 0.55 | 26 | 2.16 | 130 |

## By tier (main: stage-0 base <= 0.5, decides; harm: 0.5 < base <= 0.8)

| tier | tasks | n | base | direct | frs | blend | hybrid | frs_paper | map | map_lam | frs - blend [CI] | blend - base | frs - base |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| all | 12,13,14,18,19,36,49,52,53,56,58,59,60,62,65,71 | 160 | 0.21 | 0.47 | 0.48 | 0.45 | 0.46 | 0.46 | 0.47 | 0.51 | +0.03 [-0.05, +0.11] | +0.24 [+0.15, +0.33] | +0.27 [+0.18, +0.36] |
| main | 13,14,18,36,49,52,53,58,59,62,65,71 | 120 | 0.03 | 0.38 | 0.40 | 0.36 | 0.38 | 0.35 | 0.39 | 0.43 | +0.04 [-0.05, +0.14] | +0.33 [+0.24, +0.42] | +0.37 [+0.28, +0.46] |
| harm | 12,19,56,60 | 40 | 0.75 | 0.78 | 0.72 | 0.72 | 0.68 | 0.80 | 0.72 | 0.72 | +0.00 [-0.15, +0.12] | -0.03 [-0.25, +0.17] | -0.03 [-0.23, +0.17] |

## Paired differences (episode level; sign test over discordant pairs, bootstrap 95% CI; per-task signs)

| comparison | difference | CI | episodes +/- | p | tasks +/- | p (tasks) |
|---|---:|---|---|---:|---|---:|
| frs-base | +0.367 | [+0.28, +0.46] | 45/1 | 0.000 | 10/0 | 0.00 |
| frs-direct | +0.025 | [-0.08, +0.13] | 23/20 | 0.761 | 6/3 | 0.51 |
| frs-blend | +0.042 | [-0.05, +0.14] | 19/14 | 0.487 | 6/2 | 0.29 |
| hybrid-frs | -0.017 | [-0.11, +0.08] | 16/18 | 0.864 | 3/5 | 0.73 |
| hybrid-blend | +0.025 | [-0.07, +0.11] | 16/13 | 0.711 | 5/3 | 0.73 |
| blend-base | +0.325 | [+0.24, +0.42] | 39/0 | 0.000 | 8/0 | 0.01 |
| direct-base | +0.342 | [+0.26, +0.43] | 42/1 | 0.000 | 10/0 | 0.00 |
| frs_paper-frs | -0.050 | [-0.14, +0.05] | 14/20 | 0.392 | 3/5 | 0.73 |
| frs_paper-blend | -0.008 | [-0.11, +0.08] | 16/17 | 1.000 | 3/2 | 1.00 |
| frs_paper-base | +0.317 | [+0.23, +0.41] | 38/0 | 0.000 | 8/0 | 0.01 |
| map-direct | +0.017 | [-0.06, +0.09] | 11/9 | 0.824 | 6/3 | 0.51 |
| map-frs | -0.008 | [-0.10, +0.09] | 17/18 | 1.000 | 3/3 | 1.00 |
| map-frs_paper | +0.042 | [-0.05, +0.13] | 19/14 | 0.487 | 5/4 | 1.00 |
| map-base | +0.358 | [+0.28, +0.44] | 43/0 | 0.000 | 9/0 | 0.00 |
| map_lam-frs | +0.033 | [-0.07, +0.13] | 20/16 | 0.618 | 4/3 | 1.00 |
| map_lam-frs_paper | +0.083 | [+0.00, +0.17] | 20/10 | 0.099 | 5/2 | 0.45 |
| map_lam-blend | +0.075 | [-0.02, +0.16] | 19/10 | 0.136 | 5/2 | 0.45 |
| map_lam-map | +0.042 | [-0.05, +0.13] | 18/13 | 0.473 | 4/2 | 0.69 |
| map_lam-base | +0.400 | [+0.32, +0.49] | 48/0 | 0.000 | 8/0 | 0.01 |

## Per task (success rate of 10)

| task | base | direct | frs | blend | hybrid | frs_paper | map | map_lam | language |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 12 | 0.8 | 0.8 | 0.7 | 0.7 | 0.6 | 0.9 | 0.7 | 0.7 | put the black bowl at the back on the plate |
| 13 | 0.0 | 0.4 | 0.5 | 0.4 | 0.8 | 0.5 | 0.6 | 0.9 | put the black bowl at the front on the plate |
| 14 | 0.2 | 0.8 | 0.8 | 0.8 | 0.9 | 1.0 | 0.9 | 1.0 | put the middle black bowl on the plate |
| 18 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | put the frying pan on the stove |
| 19 | 0.8 | 0.3 | 0.2 | 0.2 | 0.1 | 0.3 | 0.2 | 0.2 | put the moka pot on the stove |
| 36 | 0.0 | 0.2 | 0.3 | 0.1 | 0.0 | 0.1 | 0.3 | 0.4 | put the white bowl on the plate |
| 49 | 0.0 | 0.6 | 0.5 | 0.6 | 0.3 | 0.6 | 0.5 | 0.4 | pick up the tomato sauce and put it in the basket |
| 52 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | pick up the milk and put it in the basket |
| 53 | 0.0 | 0.3 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | pick up the orange juice and put it in the basket |
| 56 | 0.8 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | pick up the butter and put it in the tray |
| 58 | 0.0 | 0.2 | 0.6 | 0.5 | 0.6 | 0.5 | 0.4 | 0.6 | pick up the ketchup and put it in the tray |
| 59 | 0.2 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | pick up the tomato sauce and put it in the tray |
| 60 | 0.6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | pick up the black bowl on the left and put it in the tray |
| 62 | 0.0 | 0.6 | 0.4 | 0.7 | 0.6 | 0.4 | 0.7 | 0.7 | pick up the salad dressing and put it in the tray |
| 65 | 0.0 | 0.1 | 0.2 | 0.0 | 0.1 | 0.0 | 0.2 | 0.2 | put the red mug on the left plate |
| 71 | 0.0 | 0.3 | 0.4 | 0.2 | 0.3 | 0.0 | 0.1 | 0.0 | put the red mug on the plate |

## Steered chunks (5 executed steps each)

progress = hand motion along the commanded direction; ortho = motion off it; flat dz = mean vertical motion on chunks whose command has no vertical part (negative = going down: 'affordance' pull toward grasping / placing).

| arm | chunks | progress (cm) | progress > 0 | ortho (cm) | executed shrink | flat chunks | flat dz, object phase | flat dz, container phase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference executed (direct) | 4497 | 4.11 | 0.91 | 0.86 | 1.00 | 643 | +0.25 | +0.15 |
| FRS (invert + decode) | 5292 | 1.75 | 0.85 | 0.75 | 0.54 | 827 | -0.25 | +0.35 |
| shrunk residual (blend) | 5804 | 1.16 | 0.83 | 0.69 | 0.53 | 757 | -0.16 | +0.35 |
| hybrid (blend far, FRS within 8 cm) | 5696 | 1.55 | 0.85 | 0.74 | 0.53 | 958 | -0.20 | +0.42 |
| FRS as in the paper (rot 0, grip 0, chunk-averaged noise) | 6028 | 1.14 | 0.78 | 0.77 | 0.43 | 1002 | -0.04 | +0.86 |
| noise mapper, full offset | 4457 | 4.02 | 0.88 | 0.83 | 1.00 | 725 | +0.17 | +0.09 |
| noise mapper, lam x offset (FRS strength) | 5585 | 1.35 | 0.82 | 0.83 | 0.52 | 938 | -0.25 | +0.33 |

## Amendment 3 arms: noise and side effects on steered chunks (medians)

| arm | abs(z)^2/n of executed noise | gripper change | rotation change | mapper offset error | mapper max push | push at clip |
|---|---:|---:|---:|---:|---:|---:|
| FRS as in the paper (rot 0, grip 0, chunk-averaged noise) | 1.681 | 0.012 | 0.008 | - | - | - |
| noise mapper, full offset | 4.671 | 0.007 | 0.016 | 0.051 | 3.965 | 0.004 |
| noise mapper, lam x offset (FRS strength) | 2.404 | 0.003 | 0.008 | 0.070 | 2.593 | 0.000 |

## Decision rule

- 1. FRS reproduced (frs >= base + 10 and > direct): YES
- 2. FRS ~ shrunk residual (|frs - blend| <= 5, no consistent per-task sign): YES (diff +0.042, tasks +/- [6, 2], p 0.29)
- 3. noise-specific remainder (frs >= blend + 10): NO
- 4. mapper is faithful (median executed ratio within 0.9-1.1): YES (1.00)
- 5. mapper ~ direct (|map - direct| <= 5): YES (diff +0.017)
- 4b. lam-mapper is faithful (executed ratio / lam within 0.9-1.1): YES (0.98)
- 7. same-strength mapper: map_lam - frs = +0.033; map_lam - blend = +0.075
- 6. our FRS variant representative (|frs_paper - frs| <= 5): NO; favoured FRS (frs_paper <= frs - 10): NO (diff -0.050)

## Sanity

- same noise twice -> max action difference 0; batched vs single decoder 0
- policy's own chunk, 10-step reverse Euler and back: error / noise-to-noise gap = 0.33 (median over tasks); inverted |z|^2/n = 0.23 (prior 1)
- FRS noise on commanded chunks |z|^2/n = 3.49; FRS changes gripper by 0.0131 and rotation by 0.0055 env units (we edit translation only)
- base stage 0 vs stage 1 (same seeds and noise stream) agree on 1.0 of episodes; stage-0 base rate on these tasks 0.2125
- direct moves the hand along the command on 0.91 of steered chunks (DESIGN: >= 0.90)
