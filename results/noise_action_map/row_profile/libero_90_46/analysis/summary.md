# `row_profile`: per-row noise gain vs pi0's uncertainty

- Gain data: `runs/noise_action_map/row_profile/libero_90_46/gain.npz`; task `LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket`; 32 states, t in [0, 40, 80, 120]
- Internal (normalized) action space, dims 0-6. Gain g[h,d] = central difference of action dim d per unit push of noise dim d on all rows (eps=1); sigma[h,d] = std over 64 noise samples. Early = rows 0-9 (executed), late = rows 10-49.

## H1. Does the gain track the spread?

Proportional (g = c·sigma) means: corr over rows ~1, log-log slope ~1, small row-to-row CV of g/sigma. `need` = 1/g = noise required per unit action change.

| Dim | corr(g, sigma) over rows | log-log slope | median g/sigma | CV of g/sigma over rows | sigma early/late | g early/late | need early/late |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | 0.359 | 0.57 | 1.49 | 0.36 | 0.95 | 0.91 | 1.07 |
| y | 0.713 | 0.67 | 1.78 | 0.38 | 0.92 | 0.74 | 1.26 |
| z | 0.653 | 0.51 | 1.53 | 0.41 | 0.80 | 0.79 | 1.01 |
| rx | 0.418 | 0.46 | 3.67 | 0.31 | 0.84 | 0.80 | 1.23 |
| ry | 0.268 | 0.26 | 3.69 | 0.17 | 1.04 | 0.93 | 1.08 |
| rz | 0.353 | 0.68 | 4.43 | 0.20 | 0.87 | 0.81 | 1.16 |
| grip | 0.634 | 0.46 | 2.97 | 2.36 | 0.53 | 0.35 | 1.08 |

## H2. Do gain / spread predict the inverted templates?

No `--probe` given; skipped.

## Linearity (mean gain at each push size / gain at the reference size)

| Dim | eps=0.25 | eps=1 | eps=3 |
|---|---:|---:|---:|
| x | 0.95 | 1.00 | 1.68 |
| y | 0.85 | 1.00 | 1.70 |
| z | 0.88 | 1.00 | 1.37 |
| rx | 0.89 | 1.00 | 1.61 |
| ry | 0.95 | 1.00 | 1.27 |
| rz | 0.90 | 1.00 | 1.54 |
| grip | 0.65 | 1.00 | 1.91 |

## Cross-dim coupling (executed rows; action change of column dim per unit push of row's noise dim, relative to the own-dim gain)

| push \ response | x | y | z | rx | ry | rz | grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | +1.00 | -0.04 | +0.22 | -0.01 | +0.01 | -0.02 | -0.02 |
| y | -0.25 | +1.00 | -0.10 | +0.01 | -0.03 | +0.03 | +0.07 |
| z | -0.08 | +0.15 | +1.00 | -0.01 | +0.03 | +0.03 | +0.04 |
| rx | -0.15 | +0.08 | +0.04 | +1.00 | +0.00 | +0.04 | -0.04 |
| ry | -0.04 | +0.08 | +0.01 | +0.00 | +1.00 | -0.00 | -0.08 |
| rz | +0.06 | -0.03 | +0.04 | -0.01 | +0.00 | +1.00 | +0.01 |
| grip | +0.03 | +0.11 | -0.28 | -0.01 | -0.00 | -0.00 | +1.00 |

## Temporal locality of a single-row push (translation + rotation dims)

| pushed row | share of response on that row | within ±2 rows |
|---:|---:|---:|
| 0 | 25.5% | 52.1% |
| 4 | 14.5% | 50.5% |
| 9 | 12.1% | 45.0% |
| 19 | 12.8% | 49.5% |
| 34 | 13.1% | 48.3% |
| 49 | 20.1% | 46.0% |

## Along the episode (sigma early/late, gain early/late; translation + rotation dims)

| t | states | sigma x | sigma y | sigma z | sigma rx | sigma ry | sigma rz | g x | g y | g z | g rx | g ry | g rz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-40 | 8 | 0.99 | 0.95 | 0.55 | 0.56 | 1.00 | 0.64 | 0.76 | 1.19 | 0.60 | 0.45 | 0.84 | 0.56 |
| 40-80 | 8 | 0.92 | 0.61 | 0.51 | 0.77 | 0.92 | 0.98 | 1.01 | 0.39 | 0.60 | 0.91 | 0.94 | 0.99 |
| 80- | 16 | 0.92 | 1.18 | 1.20 | 1.08 | 1.13 | 1.09 | 1.01 | 0.77 | 1.06 | 1.01 | 0.97 | 0.96 |

## Reading

- H1 holds if g/sigma is nearly constant over rows (corr and log-log slope near 1). Then the noise needed per row can be read off pi0's own sample spread: no inversion and no displacement calibration.
- H2: if the 0-parameter gain prediction (and the 1-parameter sigma prediction) has clearly higher R² than the constant-over-rows prediction, the templates' time profile IS the gain profile, and a mapper Δz[h,d] = k·v_d·a_int[d]/g[h,d] (or ∝ 1/sigma) should match the inverted templates.
- `need early/late` > 1: executed rows need more noise than later rows, as seen in the `template_transfer` templates.
- Cross-dim coupling: off-diagonal entries are the coupling a 7x7 mapper has to compensate.
- Locality near 100% on the pushed row: rows can be steered independently (segment commands).
