# `row_profile`: per-row noise gain vs pi0's uncertainty

- Gain data: `runs/noise_action_map/row_profile/phases/gain.npz`; task `open_the_middle_drawer_of_the_cabinet`; 31 states, t in [0, 40, 80, 120]
- Internal (normalized) action space, dims 0-6. Gain g[h,d] = central difference of action dim d per unit push of noise dim d on all rows (eps=1); sigma[h,d] = std over 64 noise samples. Early = rows 0-9 (executed), late = rows 10-49.

## H1. Does the gain track the spread?

Proportional (g = c·sigma) means: corr over rows ~1, log-log slope ~1, small row-to-row CV of g/sigma. `need` = 1/g = noise required per unit action change.

| Dim | corr(g, sigma) over rows | log-log slope | median g/sigma | CV of g/sigma over rows | sigma early/late | g early/late | need early/late |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | 0.309 | 0.26 | 2.27 | 0.28 | 0.95 | 0.70 | 1.43 |
| y | 0.546 | 0.60 | 2.72 | 0.40 | 0.65 | 0.52 | 1.90 |
| z | 0.731 | 0.56 | 3.16 | 0.28 | 0.80 | 0.65 | 1.51 |
| rx | 0.313 | 0.32 | 4.20 | 0.18 | 0.98 | 0.87 | 1.22 |
| ry | 0.168 | 0.11 | 4.22 | 0.14 | 1.01 | 0.90 | 1.16 |
| rz | 0.309 | 0.32 | 3.52 | 0.18 | 0.98 | 0.84 | 1.16 |
| grip | 0.129 | 1.01 | 6.56 | 0.16 | 1.06 | 0.95 | 1.04 |

## H2. Do gain / spread predict the inverted templates?

No `--probe` given; skipped.

## Linearity (mean gain at each push size / gain at the reference size)

| Dim | eps=0.25 | eps=1 | eps=3 |
|---|---:|---:|---:|
| x | 0.95 | 1.00 | 1.44 |
| y | 0.94 | 1.00 | 1.32 |
| z | 0.97 | 1.00 | 1.23 |
| rx | 0.97 | 1.00 | 1.26 |
| ry | 0.98 | 1.00 | 1.11 |
| rz | 0.97 | 1.00 | 1.32 |
| grip | 0.82 | 1.00 | 9.62 |

## Cross-dim coupling (executed rows; action change of column dim per unit push of row's noise dim, relative to the own-dim gain)

| push \ response | x | y | z | rx | ry | rz | grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | +1.00 | +0.03 | +0.13 | -0.02 | -0.01 | -0.08 | -0.00 |
| y | -0.02 | +1.00 | -0.15 | +0.01 | -0.02 | +0.03 | +0.00 |
| z | +0.11 | -0.05 | +1.00 | -0.06 | -0.00 | -0.05 | +0.00 |
| rx | -0.02 | -0.04 | -0.03 | +1.00 | -0.07 | +0.09 | -0.00 |
| ry | +0.02 | +0.01 | -0.02 | -0.07 | +1.00 | -0.08 | -0.00 |
| rz | -0.06 | -0.02 | -0.05 | +0.05 | -0.05 | +1.00 | -0.00 |
| grip | +0.39 | +0.00 | +0.16 | -0.10 | -0.03 | -0.09 | +1.00 |

## Temporal locality of a single-row push (translation + rotation dims)

| pushed row | share of response on that row | within ±2 rows |
|---:|---:|---:|
| 0 | 21.4% | 48.9% |
| 4 | 12.2% | 48.6% |
| 9 | 10.5% | 43.5% |
| 19 | 9.8% | 39.6% |
| 34 | 7.5% | 32.3% |
| 49 | 17.5% | 40.8% |

## Along the episode (sigma early/late, gain early/late; translation + rotation dims)

| t | states | sigma x | sigma y | sigma z | sigma rx | sigma ry | sigma rz | g x | g y | g z | g rx | g ry | g rz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-40 | 8 | 1.04 | 1.37 | 0.63 | 0.84 | 0.85 | 0.91 | 0.75 | 0.79 | 0.49 | 0.63 | 0.67 | 0.94 |
| 40-80 | 8 | 0.64 | 0.28 | 0.51 | 0.80 | 1.00 | 0.94 | 0.59 | 0.47 | 0.67 | 0.92 | 0.93 | 0.78 |
| 80- | 15 | 1.10 | 0.66 | 0.95 | 1.14 | 1.14 | 1.04 | 0.72 | 0.47 | 0.70 | 0.95 | 1.00 | 0.82 |

## Reading

- H1 holds if g/sigma is nearly constant over rows (corr and log-log slope near 1). Then the noise needed per row can be read off pi0's own sample spread: no inversion and no displacement calibration.
- H2: if the 0-parameter gain prediction (and the 1-parameter sigma prediction) has clearly higher R² than the constant-over-rows prediction, the templates' time profile IS the gain profile, and a mapper Δz[h,d] = k·v_d·a_int[d]/g[h,d] (or ∝ 1/sigma) should match the inverted templates.
- `need early/late` > 1: executed rows need more noise than later rows, as seen in the `template_transfer` templates.
- Cross-dim coupling: off-diagonal entries are the coupling a 7x7 mapper has to compensate.
- Locality near 100% on the pushed row: rows can be steered independently (segment commands).
