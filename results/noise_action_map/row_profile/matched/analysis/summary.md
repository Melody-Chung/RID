# `row_profile`: per-row noise gain vs pi0's uncertainty

- Gain data: `runs/noise_action_map/row_profile/matched/gain.npz`; task `open_the_middle_drawer_of_the_cabinet`; 50 states, t in [0, 10, 20, 30]
- Internal (normalized) action space, dims 0-6. Gain g[h,d] = central difference of action dim d per unit push of noise dim d on all rows (eps=1); sigma[h,d] = std over 64 noise samples. Early = rows 0-9 (executed), late = rows 10-49.

## H1. Does the gain track the spread?

Proportional (g = c·sigma) means: corr over rows ~1, log-log slope ~1, small row-to-row CV of g/sigma. `need` = 1/g = noise required per unit action change.

| Dim | corr(g, sigma) over rows | log-log slope | median g/sigma | CV of g/sigma over rows | sigma early/late | g early/late | need early/late |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | 0.467 | 0.60 | 1.95 | 0.23 | 0.81 | 0.70 | 1.43 |
| y | 0.618 | 0.35 | 3.13 | 0.38 | 0.70 | 0.70 | 1.48 |
| z | 0.600 | 0.48 | 3.17 | 0.24 | 0.58 | 0.61 | 1.59 |
| rx | 0.396 | 0.54 | 3.82 | 0.18 | 0.81 | 0.72 | 1.39 |
| ry | 0.438 | 0.49 | 3.59 | 0.17 | 0.82 | 0.73 | 1.38 |
| rz | 0.406 | 0.43 | 2.69 | 0.16 | 0.85 | 0.80 | 1.27 |
| grip | -0.011 | 0.66 | 6.21 | 0.22 | 1.09 | 0.72 | 1.01 |

## H2. Do gain / spread predict the inverted templates?

50/50 states matched the probe (`runs/noise_action_map/direction_templates/elements/probe/probe.npz`) by episode seed, t, z_base and hand position (hand difference median 0.27 mm, max 3.90 mm). dz = z_dir − z_none (own dim) from inv:flowdagger. Predictions: offset·a_int / g (no fitted parameter), offset·a_int / (c·sigma) (one c per dim), and c·offset·a_int, i.e. the same push on every row (one c per dim; Flow Control / naive style).

| Dim | cases | R² gain (0 params) | slope | R² sigma (1 param) | R² constant (1 param) | profile corr | dz early/late | predicted early/late |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| x | 200 | 0.797 | 0.75 | 0.828 | 0.885 | 0.912 | 1.33 | 1.42 |
| y | 200 | 0.413 | 0.58 | 0.659 | 0.890 | 0.726 | 1.27 | 1.48 |
| z | 200 | 0.862 | 0.79 | 0.853 | 0.886 | 0.816 | 1.45 | 1.59 |
| rx | 200 | 0.552 | 0.61 | 0.894 | 0.902 | 0.860 | 1.29 | 1.39 |
| ry | 200 | 0.943 | 0.91 | 0.912 | 0.914 | 0.810 | 1.25 | 1.38 |
| rz | 200 | 0.798 | 0.73 | 0.887 | 0.901 | 0.868 | 1.27 | 1.27 |
| grip | 200 | -865.847 | 0.03 | 0.415 | 0.434 | 0.032 | 1.07 | 1.01 |

## Linearity (mean gain at each push size / gain at the reference size)

| Dim | eps=0.25 | eps=1 | eps=3 |
|---|---:|---:|---:|
| x | 0.99 | 1.00 | 1.47 |
| y | 0.90 | 1.00 | 2.02 |
| z | 0.98 | 1.00 | 1.41 |
| rx | 0.96 | 1.00 | 1.38 |
| ry | 0.98 | 1.00 | 1.12 |
| rz | 0.98 | 1.00 | 1.34 |
| grip | 0.62 | 1.00 | 10.80 |

## Cross-dim coupling (executed rows; action change of column dim per unit push of row's noise dim, relative to the own-dim gain)

| push \ response | x | y | z | rx | ry | rz | grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | +1.00 | +0.02 | +0.10 | -0.01 | -0.00 | -0.14 | -0.00 |
| y | -0.07 | +1.00 | +0.05 | -0.04 | -0.03 | +0.14 | +0.00 |
| z | +0.14 | +0.03 | +1.00 | +0.00 | +0.06 | -0.13 | +0.00 |
| rx | +0.04 | -0.07 | +0.06 | +1.00 | +0.04 | +0.03 | -0.00 |
| ry | +0.01 | +0.05 | -0.02 | +0.03 | +1.00 | -0.11 | -0.01 |
| rz | -0.22 | +0.07 | -0.07 | -0.02 | -0.09 | +1.00 | -0.00 |
| grip | +0.29 | +0.15 | -0.09 | -0.18 | -0.15 | +0.11 | +1.00 |

## Temporal locality of a single-row push (translation + rotation dims)

| pushed row | share of response on that row | within ±2 rows |
|---:|---:|---:|
| 0 | 19.6% | 46.9% |
| 4 | 10.5% | 45.1% |
| 9 | 8.5% | 38.2% |
| 19 | 8.1% | 35.9% |
| 34 | 9.6% | 40.7% |
| 49 | 21.5% | 48.9% |

## Along the episode (sigma early/late, gain early/late; translation + rotation dims)

| t | states | sigma x | sigma y | sigma z | sigma rx | sigma ry | sigma rz | g x | g y | g z | g rx | g ry | g rz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-40 | 50 | 0.81 | 0.70 | 0.58 | 0.81 | 0.82 | 0.85 | 0.70 | 0.70 | 0.61 | 0.72 | 0.73 | 0.80 |

## Reading

- H1 holds if g/sigma is nearly constant over rows (corr and log-log slope near 1). Then the noise needed per row can be read off pi0's own sample spread: no inversion and no displacement calibration.
- H2: if the 0-parameter gain prediction (and the 1-parameter sigma prediction) has clearly higher R² than the constant-over-rows prediction, the templates' time profile IS the gain profile, and a mapper Δz[h,d] = k·v_d·a_int[d]/g[h,d] (or ∝ 1/sigma) should match the inverted templates.
- `need early/late` > 1: executed rows need more noise than later rows, as seen in the `template_transfer` templates.
- Cross-dim coupling: off-diagonal entries are the coupling a 7x7 mapper has to compensate.
- Locality near 100% on the pushed row: rows can be steered independently (segment commands).
