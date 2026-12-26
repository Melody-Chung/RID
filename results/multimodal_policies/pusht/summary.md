# `pusht`: noise steering against an action residual when the data has two modes (Push-T)

206 human demos (185 train); state input; flow policy of 19 M parameters. Values are means over training seeds (3 for `both` and `one-side`, 1 for the others).

## Part A: are the modes there, and are they in the noise?

| | two sides (`both`) | one side (`one-side`) | original demos (`human`) | regression on `both` |
|---|---:|---:|---:|---:|
| policies | 3 | 3 | 1 | 1 |
| best coverage on 50 random starts (demos: 0.90) | 0.95 | 0.85 | 0.91 | 0.92 |
| random starts with coverage ≥ 0.80 | 0.99 | 0.87 | 0.96 | 0.94 |
| symmetric states: rollouts on the positive side | 0.44 | 0.73 | 0.18 | 0.68 |
| … on the negative side | 0.53 | 0.20 | 0.62 | 0.00 |
| … no clear side | 0.04 | 0.06 | 0.20 | 0.33 |
| symmetric states where the rarer side has ≥ 25 % | 0.01 | 0.00 | 0.00 | 0.00 |
| same, pusher 5 px off the axis | 0.00 | 0.00 | 0.00 | 0.00 |
| same, pusher 10 px off the axis | 0.01 | 0.00 | 0.00 | 0.00 |
| same, pusher 20 px off the axis | 0.03 | 0.00 | 0.00 | 0.00 |
| same, pusher 40 px off the axis | 0.00 | 0.00 | 0.00 | 0.00 |
| first chunk heads to one side, rollout ends on the other | 0.00 | 0.00 | 0.00 | 0.00 |
| states with two clusters beyond a Gaussian, symmetric | 0.12 | 0.03 | 0.00 | – |
| states with two clusters beyond a Gaussian, ordinary | 0.01 | 0.01 | 0.02 | – |
| noise share of action variance, symmetric | 0.02 | 0.00 | 0.00 | – |
| noise share of action variance, ordinary | 0.00 | 0.00 | 0.00 | – |
| spread of the 8th target (sd, px), symmetric | 3 | 1 | 3 | – |
| spread of the 8th target (sd, px), ordinary | 1 | 0 | 1 | – |
| R² of the linear (Jacobian) prediction, symmetric | 0.84 | 0.86 | 0.92 | – |
| R² of the linear (Jacobian) prediction, ordinary | 0.55 | 0.27 | 0.37 | – |
| side read from the noise: AUC (0.5 = chance) | 0.99 | 0.99 | – | – |
| share of symmetric states with both sides in ≥ 5 % of the samples | 0.08 | 0.06 | 0.00 | – |

- G1 (coverage ≥ 0.80 for `human` and `both`): **pass** (0.91, 0.95)
- G2 (`both`: rarer side ≥ 25 % at half of the symmetric states): **FAIL** (0.01)
- G2 (`one-side`: rarer side ≤ 5 % of rollouts): **FAIL** (0.202)

## When are the modes lost? `both` policies along training (mean over seeds)

| training steps | policies | best coverage | states with both sides ≥ 25 % | two clusters beyond a Gaussian | noise share, symmetric | noise share, ordinary | R² linear, symmetric | error on training windows (px) | error on held-out windows (px) | spread over noises, held-out (px) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 3 | 0.79 | 0.55 | 0.83 | 0.74 | 0.18 | 0.65 | 16.6 | 16.4 | 22.1 |
| 2000 | 3 | 0.93 | 0.71 | 0.83 | 0.69 | 0.10 | 0.49 | 14.3 | 14.1 | 14.8 |
| 5000 | 3 | 0.95 | 0.42 | 0.67 | 0.64 | 0.06 | 0.37 | 11.0 | 12.9 | 9.7 |
| 10000 | 2 | 0.95 | 0.16 | 0.47 | 0.50 | 0.04 | 0.48 | 7.4 | 13.1 | 6.0 |
| 20000 | 2 | 0.95 | 0.11 | 0.21 | 0.20 | 0.02 | 0.65 | 4.8 | 13.5 | 3.1 |
| 40000 | 3 | 0.95 | 0.01 | 0.12 | 0.02 | 0.00 | 0.84 | 3.0 | 14.7 | 0.8 |

`one-side` at 2,000 steps (3 policies): best coverage 0.91, rarer side 0.422 of rollouts.

## Part B: “go around on the side you would not have taken”, policies that still have both modes (2,000 steps, post hoc)

Main metric: the commanded side was taken AND best coverage ≥ 0.80. 100 paired episodes per policy.

### Trained on two sides (`both`), 3 policies

Tuned on separate states: seed 0: noise 1 sigma (first), residual 200 px (first), matched 143 px; seed 1: noise 1.5 sigma (first), residual 250 px (first), matched 148 px; seed 2: noise 2 sigma (first), residual 200 px (first), matched 152 px.

| arm | side taken | **side and coverage** | per seed | first chunk only / until contact | median coverage | distance from the policy's own actions (1 = its own) | jerkiness (px) | noise size z²/n |
|---|---:|---:|---|---|---:|---:|---:|---:|
| policy alone, same noise | 0.00 | **0.00** | 0.00 / 0.00 / 0.00 | – | 0.95 | 0.99 | 3.2 | 0.99 |
| policy alone, new noise | 0.42 | **0.42** | 0.53 / 0.44 / 0.29 | – | 0.95 | 1.00 | 3.1 | 0.98 |
| noise push | 0.97 | **0.97** | 0.96 / 0.98 / 0.98 | 0.97 / 0.97 | 0.95 | 1.09 | 3.2 | 1.04 |
| matched residual | 0.72 | **0.72** | 0.60 / 0.76 / 0.79 | 0.72 / 0.72 | 0.95 | 6.51 | 3.9 | 0.99 |
| best residual | 0.99 | **0.99** | 0.99 / 0.99 / 0.99 | 0.99 / 0.75 | 0.95 | 9.00 | 3.3 | 0.99 |
| best of 8 | 0.93 | **0.93** | 0.98 / 0.94 / 0.86 | 0.93 / 0.93 | 0.95 | 1.07 | 3.2 | 0.97 |
| random push | 0.07 | **0.07** | 0.07 / 0.10 / 0.04 | 0.07 / 0.07 | 0.95 | 1.04 | 3.2 | 1.04 |

### Trained on one side (`one-side`), 3 policies

Tuned on separate states: seed 0: noise 2 sigma (first), residual 250 px (first), matched 147 px; seed 1: noise 2 sigma (contact), residual 250 px (first), matched 124 px; seed 2: noise 2 sigma (first), residual 200 px (first), matched 156 px.

| arm | side taken | **side and coverage** | per seed | first chunk only / until contact | median coverage | distance from the policy's own actions (1 = its own) | jerkiness (px) | noise size z²/n |
|---|---:|---:|---|---|---:|---:|---:|---:|
| policy alone, same noise | 0.00 | **0.00** | 0.00 / 0.00 / 0.00 | – | 0.95 | 1.01 | 3.1 | 0.99 |
| policy alone, new noise | 0.27 | **0.27** | 0.31 / 0.21 / 0.30 | – | 0.95 | 1.03 | 3.1 | 0.98 |
| noise push | 0.85 | **0.84** | 0.87 / 0.72 / 0.94 | 0.85 / 0.85 | 0.95 | 1.33 | 3.2 | 1.09 |
| matched residual | 0.72 | **0.70** | 0.74 / 0.46 / 0.91 | 0.66 / 0.69 | 0.95 | 6.99 | 4.1 | 0.99 |
| best residual | 1.00 | **1.00** | 1.00 / 1.00 / 1.00 | 1.00 / 0.75 | 0.96 | 11.81 | 3.1 | 0.99 |
| best of 8 | 0.65 | **0.65** | 0.68 / 0.52 / 0.75 | 0.65 / 0.65 | 0.95 | 1.18 | 3.2 | 1.02 |
| random push | 0.05 | **0.05** | 0.07 / 0.01 / 0.08 | 0.05 / 0.05 | 0.95 | 1.07 | 3.2 | 1.09 |

Paired differences of the main metric (points), 95 % interval over the 40 states, exact McNemar p:

| comparison | `both` | `one-side` |
|---|---|---|
| noise - resid_best | -2 (-4 to +0), p = 0.23 | -16 (-21 to -10), p = 1.4e-14 |
| noise - resid_matched | +26 (+18 to +33), p = 5.1e-19 | +14 (+4 to +23), p = 1.7e-05 |
| best8 - noise | -5 (-8 to -2), p = 0.0094 | -19 (-26 to -13), p = 9.7e-12 |
| noise - random | +90 (+86 to +94), p = 5.3e-82 | +79 (+73 to +85), p = 9.1e-72 |
| best8 - resid_best | -6 (-10 to -3), p = 0.00016 | -35 (-43 to -27), p = 4.9e-32 |

One-mode control (final `one-side`): noise - resid_best -99 points, p = 1.6e-89.

**By the thresholds of section 6: the noise push does no better than a residual.**

## Part B: “go around on the side you would not have taken”, final policies (40,000 steps)

Main metric: the commanded side was taken AND best coverage ≥ 0.80. 100 paired episodes per policy.

### Trained on two sides (`both`), 3 policies

Tuned on separate states: seed 0: noise 1 sigma (first), residual 160 px (first), matched 7 px; seed 1: noise 1.5 sigma (first), residual 160 px (first), matched 13 px; seed 2: noise 1.5 sigma (first), residual 160 px (first), matched 14 px.

| arm | side taken | **side and coverage** | per seed | first chunk only / until contact | median coverage | distance from the policy's own actions (1 = its own) | jerkiness (px) | noise size z²/n |
|---|---:|---:|---|---|---:|---:|---:|---:|
| policy alone, same noise | 0.00 | **0.00** | 0.00 / 0.00 / 0.00 | – | 0.96 | 1.01 | 2.1 | 0.99 |
| policy alone, new noise | 0.01 | **0.01** | 0.00 / 0.01 / 0.01 | – | 0.96 | 1.02 | 2.2 | 0.98 |
| noise push | 0.04 | **0.04** | 0.01 / 0.04 / 0.07 | 0.04 / 0.04 | 0.96 | 1.08 | 2.2 | 1.02 |
| matched residual | 0.00 | **0.00** | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 | 0.96 | 4.02 | 2.2 | 0.99 |
| best residual | 1.00 | **1.00** | 1.00 / 0.99 / 1.00 | 1.00 / 0.59 | 0.95 | 124.10 | 2.9 | 0.99 |
| best of 8 | 0.02 | **0.02** | 0.02 / 0.00 / 0.05 | 0.02 / 0.02 | 0.96 | 1.11 | 2.2 | 1.02 |
| random push | 0.00 | **0.00** | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 | 0.96 | 1.01 | 2.1 | 1.02 |

### Trained on one side (`one-side`), 3 policies

Tuned on separate states: seed 0: noise 0.5 sigma (first), residual 200 px (first), matched 1 px; seed 1: noise 2 sigma (first), residual 200 px (first), matched 8 px; seed 2: noise 2 sigma (first), residual 160 px (first), matched 5 px.

| arm | side taken | **side and coverage** | per seed | first chunk only / until contact | median coverage | distance from the policy's own actions (1 = its own) | jerkiness (px) | noise size z²/n |
|---|---:|---:|---|---|---:|---:|---:|---:|
| policy alone, same noise | 0.00 | **0.00** | 0.00 / 0.00 / 0.00 | – | 0.96 | 1.01 | 2.3 | 0.99 |
| policy alone, new noise | 0.00 | **0.00** | 0.00 / 0.01 / 0.00 | – | 0.96 | 1.00 | 2.3 | 0.98 |
| noise push | 0.01 | **0.01** | 0.00 / 0.03 / 0.00 | 0.01 / 0.01 | 0.96 | 1.21 | 2.4 | 1.05 |
| matched residual | 0.00 | **0.00** | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 | 0.96 | 2.46 | 2.4 | 0.99 |
| best residual | 1.00 | **1.00** | 1.00 / 1.00 / 0.99 | 1.00 / 0.67 | 0.96 | 219.28 | 3.0 | 0.99 |
| best of 8 | 0.00 | **0.00** | 0.00 / 0.01 / 0.00 | 0.00 / 0.00 | 0.96 | 1.13 | 2.3 | 1.04 |
| random push | 0.00 | **0.00** | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 | 0.96 | 1.04 | 2.3 | 1.05 |

Paired differences of the main metric (points), 95 % interval over the 40 states, exact McNemar p:

| comparison | `both` | `one-side` |
|---|---|---|
| noise - resid_best | -96 (-98 to -93), p = 8e-87 | -99 (-100 to -97), p = 1.6e-89 |
| noise - resid_matched | +4 (+1 to +7), p = 0.00049 | +1 (+0 to +3), p = 0.25 |
| best8 - noise | -2 (-3 to -0), p = 0.12 | -1 (-2 to +0), p = 0.5 |
| noise - random | +4 (+1 to +7), p = 0.00049 | +1 (+0 to +3), p = 0.25 |
| best8 - resid_best | -97 (-99 to -95), p = 2.5e-88 | -99 (-100 to -98), p = 3.9e-90 |

One-mode control (`one-side` at the same step): noise - resid_best -99 points, p = 1.6e-89.

**By the thresholds of section 6: the noise push does worse than a residual.**

## Sanity

- same noise twice: max difference flow_both_s0 0, flow_both_s0_k1 0, flow_both_s0_k2 0, flow_both_s0_k5 0, flow_both_s1 0, flow_both_s1_k1 0, flow_both_s1_k10 0, flow_both_s1_k2 0, flow_both_s1_k20 0, flow_both_s1_k5 0, flow_both_s2 0, flow_both_s2_k1 0, flow_both_s2_k10 0, flow_both_s2_k2 0, flow_both_s2_k20 0, flow_both_s2_k5 0, flow_human_s0 0, flow_human_s0_k1 0, flow_human_s0_k10 0, flow_human_s0_k2 0, flow_human_s0_k20 0, flow_human_s0_k5 0, flow_one-side_s0 0, flow_one-side_s0_k1 0, flow_one-side_s0_k2 0, flow_one-side_s1 0, flow_one-side_s1_k1 0, flow_one-side_s1_k10 0, flow_one-side_s1_k2 0, flow_one-side_s1_k20 0, flow_one-side_s1_k5 0, flow_one-side_s2 0, flow_one-side_s2_k1 0, flow_one-side_s2_k10 0, flow_one-side_s2_k2 0, flow_one-side_s2_k20 0, flow_one-side_s2_k5 0, regress_both_s0 0, regress_both_s0_k1 0, regress_both_s0_k10 0, regress_both_s0_k2 0, regress_both_s0_k20 0, regress_both_s0_k5 0

![](fig_modes.png)

![](fig_steer.png)
