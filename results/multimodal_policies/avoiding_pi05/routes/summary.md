# `avoiding_pi05`: D3IL Avoiding, pi0.5 (fine-tuned by a third party), one fixed start, one closed-loop rollout per noise seed

Variant: prompt 'avoid the obstacles and reach the goal', horizon 10, exec 5, discrete state True, wrist zeros.

- rollouts: 50; **success 22%**, collisions 56%
- **distinct routes among successes: 6** (the human demos cover 24); D3IL route entropy (log base 24, successes): **0.48** (0 = one route, 1 = all 24 equally)
- first obstacle: right side 34% of 47 rollouts that reached it
- does the first re-plan decide the first-obstacle side? AUC of the first chunk's x drift 0.89; of its noise (mean over rows, x dim) 0.79, (y dim) 0.49 (0.5 = no information)

| route (first obstacle / second level / third level) | successes |
|---|---:|
| left/outer-/b | 5 |
| left/middle/b | 2 |
| left/outer-/c | 1 |
| right/middle/b | 1 |
| right/outer+/c | 1 |
| right/outer+/d | 1 |

## Open loop: 128 noises at each of 16 saved re-plan states

- states where the chunk end point splits in two along x beyond a Gaussian null (two-means ratio > 0.71, the null's 99th percentile): **75%**
- spread of the chunk end point: x sd median 5.21 cm, y sd median 1.45 cm

| episode | step | hand y (m) | x sd cm | split ratio | two-sided |
|---:|---:|---:|---:|---:|---|
| 0 | 0 | -0.280 | 3.94 | 0.66 |  |
| 0 | 5 | -0.265 | 5.15 | 0.90 | yes |
| 0 | 10 | -0.217 | 4.57 | 0.86 | yes |
| 0 | 15 | -0.147 | 4.97 | 0.89 | yes |
| 0 | 20 | -0.079 | 5.50 | 0.83 | yes |
| 0 | 25 | -0.023 | 5.59 | 0.89 | yes |
| 0 | 30 | +0.032 | 5.81 | 0.82 | yes |
| 0 | 35 | +0.095 | 5.66 | 0.74 | yes |
| 0 | 40 | +0.147 | 6.89 | 0.83 | yes |
| 0 | 45 | +0.201 | 5.78 | 0.72 | yes |
| 0 | 50 | +0.237 | 1.73 | 0.57 |  |
| 0 | 55 | +0.290 | 2.55 | 0.58 |  |
| 1 | 0 | -0.280 | 3.94 | 0.66 |  |
| 1 | 5 | -0.260 | 5.28 | 0.92 | yes |
| 1 | 10 | -0.225 | 5.49 | 0.92 | yes |
| 1 | 15 | -0.159 | 4.50 | 0.92 | yes |
