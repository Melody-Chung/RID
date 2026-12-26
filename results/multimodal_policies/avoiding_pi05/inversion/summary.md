# `avoiding_pi05` (inversion): noise recovered by inversion on D3IL Avoiding (two ways at one state)

| | pi0.5 (VLA) | small policy, 2,000 steps (3 seeds) | small policy, 40,000 steps (3 seeds) |
|---|---:|---:|---:|
| states inverted (dropped: round trip > 0.2) | 288 (1) | 288 (1) | 288 (1) |
| round-trip error, demo chunk / own chunk | 0.011 / 0.009 | 0.002 / 0.002 | 0.003 / 0.003 |
| noise size: demo / own / wrong chunk (ordinary = 1) | 1.27 / 0.74 / 2.01 | 1.65 / 1.65 / 3.18 | 2.19 / 1.51 / 8.14 |
| **M1** side read from the noise at the start (chance 0.50) | 0.91 (p = 0.0005) | 0.80 (p = 0.0005) | 0.75 (p = 0.0005) |
| the same read from the action chunk itself | 0.88 | 0.98 | 0.98 |
| **M2** direction from the other two rows, AUC (mean; row 1 / 2 / 3) | 0.92 (0.84 / 0.96 / 0.96) | 0.53 (0.52 / 0.51 / 0.57) | 0.82 (0.79 / 0.74 / 0.92) |
| direction from the same row, AUC (leave one demo out) | 0.96 / 0.98 / 0.96 | 0.87 / 0.58 / 0.68 | 0.83 / 0.74 / 0.92 |
| cos between the rows' directions (1-2 / 1-3 / 2-3) | 0.49 / 0.47 / 0.86 | -0.02 / 0.06 / 0.20 | 0.45 / 0.61 / 0.76 |
| share of the direction on the x dim of the noise, row 1 / 2 / 3 | 0.91 / 0.85 / 0.96 | 0.77 / 0.55 / 0.55 | 0.83 / 0.92 / 0.95 |
| **M3** swap: right noise − left noise, share going right (row 2 / 3) | +0.29 (+0.44 / +0.14), +1.8 cm | +0.39 (+0.49 / +0.30), +0.9 cm | +0.31 (+0.32 / +0.29), +0.1 cm |
| **M4** cos with the direction of ordinary noise, row 1 / 2 / 3 | 0.72 / 0.84 / 0.58 | 0.52 / 0.08 / 0.08 | 0.68 / 0.31 / 0.30 |
| **M5** 4 edits told apart (chance 0.25) | 1.00 | 1.00 | 1.00 |
| share of the noise change on the edited dim, +x / −x / +y / −y | 0.80 / 0.69 / 0.97 / 0.35 | 0.61 / 0.60 / 0.82 / 0.76 | 0.93 / 0.93 / 0.91 / 0.94 |
| shape at the start: R² line / two levels | 0.50 / 0.47 | 0.32 / 0.30 | 0.46 / 0.41 |
| ordinary noises that go right at the start | 0.56 | 0.56 | 0.54 |
| **rule** | **regular at one state, partly shared** | **not regular** | **not regular** |

Checks: pi05: {'determinism': 0.0, 'openpi_sampler_cm': 0.0020025006628957703, 'pad_abs_max': 0.011947393417358398}; k2: {'determinism': 0.0009767413139343262}; k2: {'determinism': 0.0010786056518554688}; k2: {'determinism': 0.002820223569869995}; k40: {'determinism': 0.0008941888809204102}; k40: {'determinism': 0.0007969737052918591}; k40: {'determinism': 0.0008625835180282593}

Rule: M1 >= 0.80 with p < 0.01, M2 >= 0.75, M3 >= 0.30 (DESIGN.md).
