# `row_profile`: per-row noise gain vs pi0's uncertainty

- Gain data: `runs/noise_action_map/row_profile/libero_goal_8/gain.npz`; task `put_the_bowl_on_the_plate`; 21 states, t in [0, 40, 80, 120]
- Internal (normalized) action space, dims 0-6. Gain g[h,d] = central difference of action dim d per unit push of noise dim d on all rows (eps=1); sigma[h,d] = std over 64 noise samples. Early = rows 0-9 (executed), late = rows 10-49.

## H1. Does the gain track the spread?

Proportional (g = c·sigma) means: corr over rows ~1, log-log slope ~1, small row-to-row CV of g/sigma. `need` = 1/g = noise required per unit action change.

| Dim | corr(g, sigma) over rows | log-log slope | median g/sigma | CV of g/sigma over rows | sigma early/late | g early/late | need early/late |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | 0.394 | 0.25 | 1.38 | 0.42 | 0.81 | 0.81 | 1.11 |
| y | 0.316 | 0.28 | 1.97 | 0.33 | 0.98 | 0.96 | 1.14 |
| z | 0.606 | 0.40 | 1.54 | 0.37 | 0.65 | 0.63 | 1.27 |
| rx | 0.300 | 0.30 | 3.43 | 0.27 | 0.98 | 0.78 | 1.27 |
| ry | 0.120 | 0.10 | 3.54 | 0.20 | 0.92 | 0.82 | 1.24 |
| rz | 0.409 | 0.68 | 4.62 | 0.19 | 0.79 | 0.67 | 1.31 |
| grip | 0.677 | 0.52 | 3.94 | 2.02 | 0.70 | 0.64 | 1.11 |

## H2. Do gain / spread predict the inverted templates?

No `--probe` given; skipped.

## Linearity (mean gain at each push size / gain at the reference size)

| Dim | eps=0.25 | eps=1 | eps=3 |
|---|---:|---:|---:|
| x | 0.95 | 1.00 | 1.74 |
| y | 0.89 | 1.00 | 1.86 |
| z | 0.99 | 1.00 | 1.23 |
| rx | 0.90 | 1.00 | 1.63 |
| ry | 0.95 | 1.00 | 1.33 |
| rz | 0.87 | 1.00 | 1.61 |
| grip | 1.20 | 1.00 | 1.40 |

## Cross-dim coupling (executed rows; action change of column dim per unit push of row's noise dim, relative to the own-dim gain)

| push \ response | x | y | z | rx | ry | rz | grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | +1.00 | +0.01 | +0.20 | -0.02 | +0.02 | -0.00 | +0.04 |
| y | +0.04 | +1.00 | +0.03 | -0.06 | -0.03 | +0.02 | -0.09 |
| z | +0.35 | +0.01 | +1.00 | -0.04 | +0.02 | +0.04 | -0.21 |
| rx | -0.11 | -0.17 | -0.03 | +1.00 | +0.03 | +0.02 | +0.00 |
| ry | +0.11 | -0.03 | +0.05 | +0.03 | +1.00 | +0.04 | -0.13 |
| rz | +0.02 | +0.06 | +0.05 | -0.04 | +0.04 | +1.00 | -0.15 |
| grip | +0.23 | +0.12 | -0.29 | -0.02 | -0.01 | -0.02 | +1.00 |

## Temporal locality of a single-row push (translation + rotation dims)

| pushed row | share of response on that row | within ±2 rows |
|---:|---:|---:|
| 0 | 24.2% | 52.9% |
| 4 | 15.3% | 53.1% |
| 9 | 12.3% | 46.4% |
| 19 | 9.8% | 37.9% |
| 34 | 11.5% | 43.6% |
| 49 | 16.5% | 37.9% |

## Along the episode (sigma early/late, gain early/late; translation + rotation dims)

| t | states | sigma x | sigma y | sigma z | sigma rx | sigma ry | sigma rz | g x | g y | g z | g rx | g ry | g rz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-40 | 8 | 0.72 | 1.11 | 0.33 | 0.97 | 0.72 | 0.51 | 0.69 | 1.07 | 0.38 | 0.66 | 0.76 | 0.45 |
| 40-80 | 8 | 0.65 | 0.58 | 0.78 | 0.81 | 1.06 | 1.12 | 0.98 | 0.78 | 0.89 | 0.87 | 0.90 | 0.94 |
| 80- | 5 | 1.77 | 1.95 | 1.53 | 1.55 | 1.06 | 1.36 | 0.87 | 1.00 | 0.79 | 0.86 | 0.77 | 0.96 |

## Reading

- H1 holds if g/sigma is nearly constant over rows (corr and log-log slope near 1). Then the noise needed per row can be read off pi0's own sample spread: no inversion and no displacement calibration.
- H2: if the 0-parameter gain prediction (and the 1-parameter sigma prediction) has clearly higher R² than the constant-over-rows prediction, the templates' time profile IS the gain profile, and a mapper Δz[h,d] = k·v_d·a_int[d]/g[h,d] (or ∝ 1/sigma) should match the inverted templates.
- `need early/late` > 1: executed rows need more noise than later rows, as seen in the `template_transfer` templates.
- Cross-dim coupling: off-diagonal entries are the coupling a 7x7 mapper has to compensate.
- Locality near 100% on the pushed row: rows can be steered independently (segment commands).
