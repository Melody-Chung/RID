# `row_profile`: per-row noise gain vs pi0's uncertainty

- Gain data: `runs/noise_action_map/row_profile/libero_spatial_0/gain.npz`; task `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate`; 21 states, t in [0, 40, 80, 120]
- Internal (normalized) action space, dims 0-6. Gain g[h,d] = central difference of action dim d per unit push of noise dim d on all rows (eps=1); sigma[h,d] = std over 64 noise samples. Early = rows 0-9 (executed), late = rows 10-49.

## H1. Does the gain track the spread?

Proportional (g = c·sigma) means: corr over rows ~1, log-log slope ~1, small row-to-row CV of g/sigma. `need` = 1/g = noise required per unit action change.

| Dim | corr(g, sigma) over rows | log-log slope | median g/sigma | CV of g/sigma over rows | sigma early/late | g early/late | need early/late |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | 0.340 | 0.25 | 1.60 | 0.39 | 0.85 | 0.72 | 1.22 |
| y | 0.240 | 0.05 | 1.90 | 0.33 | 0.92 | 0.86 | 1.09 |
| z | 0.550 | 0.59 | 1.59 | 0.42 | 0.77 | 0.67 | 1.20 |
| rx | 0.314 | 0.02 | 2.99 | 0.27 | 0.83 | 0.75 | 1.37 |
| ry | 0.186 | 0.27 | 3.33 | 0.21 | 0.91 | 0.79 | 1.28 |
| rz | 0.335 | 0.45 | 3.83 | 0.24 | 0.83 | 0.70 | 1.56 |
| grip | 0.581 | 0.42 | 4.41 | 2.21 | 0.57 | 0.54 | 1.16 |

## H2. Do gain / spread predict the inverted templates?

No `--probe` given; skipped.

## Linearity (mean gain at each push size / gain at the reference size)

| Dim | eps=0.25 | eps=1 | eps=3 |
|---|---:|---:|---:|
| x | 0.89 | 1.00 | 1.50 |
| y | 0.84 | 1.00 | 1.56 |
| z | 1.06 | 1.00 | 1.14 |
| rx | 0.84 | 1.00 | 1.72 |
| ry | 0.94 | 1.00 | 1.39 |
| rz | 0.88 | 1.00 | 1.57 |
| grip | 0.60 | 1.00 | 1.16 |

## Cross-dim coupling (executed rows; action change of column dim per unit push of row's noise dim, relative to the own-dim gain)

| push \ response | x | y | z | rx | ry | rz | grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | +1.00 | +0.02 | +0.18 | -0.03 | +0.01 | -0.01 | +0.04 |
| y | -0.02 | +1.00 | -0.06 | -0.08 | -0.04 | +0.04 | +0.02 |
| z | +0.09 | -0.07 | +1.00 | -0.00 | +0.06 | -0.01 | +0.02 |
| rx | -0.14 | -0.20 | -0.06 | +1.00 | +0.04 | -0.01 | -0.04 |
| ry | +0.00 | -0.12 | +0.12 | +0.05 | +1.00 | +0.07 | -0.05 |
| rz | +0.02 | +0.06 | -0.01 | -0.05 | +0.05 | +1.00 | -0.03 |
| grip | +0.26 | +0.24 | -0.27 | -0.02 | -0.04 | -0.03 | +1.00 |

## Temporal locality of a single-row push (translation + rotation dims)

| pushed row | share of response on that row | within ±2 rows |
|---:|---:|---:|
| 0 | 27.5% | 55.8% |
| 4 | 14.4% | 50.4% |
| 9 | 10.3% | 39.3% |
| 19 | 11.8% | 42.1% |
| 34 | 12.2% | 44.4% |
| 49 | 17.5% | 39.1% |

## Along the episode (sigma early/late, gain early/late; translation + rotation dims)

| t | states | sigma x | sigma y | sigma z | sigma rx | sigma ry | sigma rz | g x | g y | g z | g rx | g ry | g rz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-40 | 8 | 0.68 | 0.79 | 0.46 | 0.67 | 0.65 | 0.40 | 0.54 | 0.75 | 0.53 | 0.64 | 0.71 | 0.36 |
| 40-80 | 8 | 0.68 | 0.84 | 0.72 | 0.76 | 0.87 | 0.91 | 1.00 | 1.17 | 0.98 | 0.84 | 0.86 | 0.94 |
| 80- | 5 | 2.05 | 1.69 | 1.50 | 1.59 | 1.42 | 1.71 | 0.74 | 0.78 | 0.60 | 0.81 | 0.81 | 0.94 |

## Reading

- H1 holds if g/sigma is nearly constant over rows (corr and log-log slope near 1). Then the noise needed per row can be read off pi0's own sample spread: no inversion and no displacement calibration.
- H2: if the 0-parameter gain prediction (and the 1-parameter sigma prediction) has clearly higher R² than the constant-over-rows prediction, the templates' time profile IS the gain profile, and a mapper Δz[h,d] = k·v_d·a_int[d]/g[h,d] (or ∝ 1/sigma) should match the inverted templates.
- `need early/late` > 1: executed rows need more noise than later rows, as seen in the `template_transfer` templates.
- Cross-dim coupling: off-diagonal entries are the coupling a 7x7 mapper has to compensate.
- Locality near 100% on the pushed row: rows can be steered independently (segment commands).
