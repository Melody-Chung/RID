# `variance_share`: how concentrated is the noise → action map of LIBERO VLAs for in-distribution noise?

256 noises per state; first 8 executed steps; hand displacement in cm (`vlm_planner` mapper). Medians over states.

| | pi0-LIBERO, unseen tasks (libero_90) | pi0-LIBERO, trained tasks (libero_10) | pi0.5-LIBERO, unseen tasks (libero_90) | pi0.5-LIBERO, trained tasks (libero_10) |
|---|---:|---:|---:|---:|
| states / with Jacobian | 120 / 60 | 120 / 60 | 120 / 60 | 120 / 60 |
| **noise share of action variance** (median over action dims) | 0.063 | 0.014 | 0.044 | 0.022 |
| 95 % interval (bootstrap over episodes) | 0.055–0.107 | 0.011–0.077 | 0.031–0.113 | 0.015–0.032 |
| noise share inside one task | 0.094 | 0.063 | 0.056 | 0.025 |
| noise share, noise cut to ±2 | 0.046 | 0.010 | 0.034 | 0.016 |
| spread of the hand: PC1 sd (cm) | 0.60 | 0.46 | 0.40 | 0.27 |
| same, noise cut to ±2 | 0.50 | 0.39 | 0.34 | 0.23 |
| mean motion (cm) | 4.52 | 4.95 | 4.26 | 5.05 |
| **sigmas needed for 4 cm** | 6.7 | 8.7 | 10.0 | 15.0 |
| **states with 4 cm inside 2 sigma** | 0% | 0% | 1% | 0% |
| measured move at c = ±2 along the best direction (cm) | 1.02 | 0.85 | 0.70 | 0.54 |
| largest move inside a ±1.5 box, linear estimate (cm) | 7.3 | 5.7 | 2.9 | 2.5 |
| states where that box reaches 4 cm | 83% | 77% | 33% | 12% |
| **states with two motion clusters beyond a Gaussian** (1 % expected by chance) | 5.8% | 1.7% | 5.8% | 3.3% |
| of these, with samples spanning ≥ 4 cm | 5.0% | 0.0% | 3.3% | 1.7% |
| states with a gripper split ≥ 20 % | 4% | 6% | 9% | 3% |
| Jacobian: directions holding 90 % | 6 | 7 | 6 | 7 |
| Jacobian: share on the matching action dim | 0.89 | 0.90 | 0.84 | 0.85 |
| Jacobian: ‖J‖² / sample variance (1 = explains all) | 0.90 | 0.92 | 0.91 | 0.88 |
| R² of the linear prediction | 0.86 | 0.89 | 0.83 | 0.88 |
| cosine between Jacobians at different noises | 0.90 | 0.97 | 0.93 | 0.96 |
| share of ‖J‖² that `jacobian`'s block missed | 0.07 | 0.06 | 0.01 | 0.01 |
| of which padding dims / rows ≥ 10 | 0.01 / 0.06 | 0.01 / 0.05 | 0.01 / 0.00 | 0.01 / 0.00 |
| **verdict (rule fixed before the run)** | **in between** | **effectively v(o)** | **in between** | **effectively v(o)** |

## Noise share per action dim

| | x | y | z | rx | ry | rz | grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| pi0-LIBERO, unseen | 0.062 | 0.032 | 0.046 | 0.143 | 0.320 | 0.063 | 0.086 |
| pi0-LIBERO, trained | 0.050 | 0.014 | 0.024 | 0.005 | 0.010 | 0.001 | 0.064 |
| pi0.5-LIBERO, unseen | 0.044 | 0.022 | 0.040 | 0.063 | 0.103 | 0.030 | 0.116 |
| pi0.5-LIBERO, trained | 0.022 | 0.006 | 0.010 | 0.066 | 0.052 | 0.020 | 0.059 |

## Can a chosen noise move the hand 4 cm? (add-on after the main run, 30 states per column)

Measured median motion in cm along the hand direction that noise moves most; in brackets: size of the noise |z|²/n (1 = ordinary), share of states ≥ 4 cm.

| noise | pi0-LIBERO, unseen | pi0-LIBERO, trained | pi0.5-LIBERO, unseen | pi0.5-LIBERO, trained |
|---|---:|---:|---:|---:|
| largest of 256 random draws | 1.69 (1.00, 3%) | 1.40 (1.00, 0%) | 1.32 (1.00, 3%) | 0.90 (1.00, 0%) |
| ordinary values, signs lined up | 3.07 (1.02, 30%) | 2.29 (1.02, 0%) | 1.65 (1.04, 10%) | 1.14 (1.04, 3%) |
| every element at ±1.5, signs lined up | 5.46 (2.25, 73%) | 3.97 (2.25, 47%) | 3.89 (2.25, 50%) | 2.52 (2.25, 13%) |
| push along one direction, sized for 4 cm | 4.16 (1.06, 57%) | 4.09 (1.08, 53%) | 5.81 (1.54, 70%) | 7.03 (2.02, 80%) |
| sigmas of that push | 8.1 | 10.1 | 12.7 | 17.7 |

## Sanity

- same noise twice: max difference 0, 0, 0, 0
- our sampler vs OpenPI's, executed rows: max 0.046, 0.012, 0.185, 0.005
- `jacobian` block recomputed: cos 0.998, norm ratio 0.990; cos 0.997, norm ratio 0.993; cos 0.998, norm ratio 1.001; cos 0.998, norm ratio 1.000; cos 1.000, norm ratio 1.001; cos 0.995, norm ratio 0.995
- exact Jacobian vs finite differences along random directions (cos, size ratio): 0.984, 0.999; 0.971, 0.962; 0.958, 0.969; 0.988, 0.986; 0.905, 0.897; 0.907, 0.898; 0.981, 0.977; 0.954, 0.978; 0.756, 0.763; 0.969, 0.951; 0.981, 1.003; 0.867, 0.846; 0.986, 0.998; 0.335, 0.281; 0.958, 0.935; 0.982, 0.976; 0.904, 0.904; 0.911, 0.903; 0.956, 0.964; 0.929, 0.927; 0.729, 0.741; 0.903, 0.920; 0.960, 0.954; 0.876, 0.861

![](fig_variance_share.png)
