# `jacobian`, part 1: noise -> action Jacobian by phase (517 states)

Medians. dim_diag / xyz_diag: share of the response on the matching action dim (1 = diagonal). same_row / near2 / far5: share on the same time step / within +-2 / >= 5 steps later. nonlin: |J(h=2) - J(h=0.5)| / |J(h=0.5)|. eff_rank of the 70x112 Jacobian.

## By phase

| group | states | dim_diag | xyz_diag | grip_cross | same_row | near2 | far5 | gain | nonlin | eff_rank | spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 517 | 0.84 | 0.91 | 2.37 | 0.32 | 0.84 | 0.06 | 0.80 | 0.33 | 16.93 | 0.36 |
| free | 268 | 0.84 | 0.92 | 2.38 | 0.31 | 0.83 | 0.06 | 0.78 | 0.30 | 17.42 | 0.37 |
| near_obj | 108 | 0.86 | 0.91 | 2.36 | 0.34 | 0.86 | 0.05 | 0.90 | 0.38 | 15.26 | 0.38 |
| grasp | 24 | 0.82 | 0.86 | 1.91 | 0.34 | 0.88 | 0.04 | 1.41 | 0.84 | 8.41 | 0.39 |
| carry | 75 | 0.77 | 0.90 | 2.43 | 0.30 | 0.79 | 0.10 | 0.51 | 0.42 | 23.26 | 0.26 |
| place | 30 | 0.82 | 0.89 | 2.39 | 0.42 | 0.88 | 0.05 | 0.74 | 0.29 | 18.83 | 0.28 |
| after | 12 | 0.85 | 0.91 | 2.28 | 0.39 | 0.90 | 0.03 | 1.02 | 0.83 | 14.94 | 0.42 |

## Contact / bottleneck (hand < 5 cm from the object, or holding within 8 cm of the container) and decision points (pi0's samples hold a real choice)

| group | states | dim_diag | xyz_diag | grip_cross | same_row | near2 | far5 | gain | nonlin | eff_rank | spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| contact | 142 | 0.81 | 0.89 | 2.37 | 0.34 | 0.85 | 0.06 | 0.68 | 0.40 | 18.59 | 0.30 |
| no contact | 375 | 0.85 | 0.92 | 2.37 | 0.32 | 0.84 | 0.06 | 0.83 | 0.31 | 16.67 | 0.39 |
| decision point | 41 | 0.81 | 0.85 | 1.97 | 0.34 | 0.84 | 0.04 | 2.14 | 0.81 | 9.43 | 0.64 |
| no choice | 476 | 0.84 | 0.91 | 2.38 | 0.32 | 0.84 | 0.06 | 0.76 | 0.32 | 17.34 | 0.34 |
| bimodal > 2 | 191 | 0.82 | 0.89 | 2.35 | 0.32 | 0.83 | 0.06 | 0.80 | 0.36 | 16.13 | 0.38 |

## By hand-object distance (not holding)

| group | states | dim_diag | xyz_diag | grip_cross | same_row | near2 | far5 | gain | nonlin | eff_rank | spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-3 cm | 6 | 0.83 | 0.89 | 2.23 | 0.38 | 0.88 | 0.04 | 0.83 | 0.54 | 16.11 | 0.38 |
| 3-6 cm | 57 | 0.84 | 0.88 | 2.16 | 0.32 | 0.86 | 0.04 | 1.10 | 0.93 | 13.92 | 0.37 |
| 6-10 cm | 37 | 0.89 | 0.92 | 2.35 | 0.35 | 0.86 | 0.05 | 0.91 | 0.30 | 14.83 | 0.41 |
| 10-20 cm | 75 | 0.82 | 0.90 | 2.41 | 0.33 | 0.84 | 0.06 | 0.82 | 0.29 | 16.61 | 0.39 |
| 20-inf cm | 225 | 0.85 | 0.92 | 2.38 | 0.31 | 0.83 | 0.06 | 0.80 | 0.30 | 17.35 | 0.37 |

## Cross-dim coupling, free-space (energy normalised by the two diagonal entries; rows = noise dim)

| noise \ action | x | y | z | rx | ry | rz | g |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | 1.00 | 0.04 | 0.06 | 0.02 | 0.03 | 0.04 | 0.05 |
| y | 0.05 | 1.00 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 |
| z | 0.08 | 0.05 | 1.00 | 0.04 | 0.05 | 0.04 | 0.06 |
| rx | 0.03 | 0.04 | 0.04 | 1.00 | 0.11 | 0.07 | 0.06 |
| ry | 0.04 | 0.04 | 0.05 | 0.10 | 1.00 | 0.10 | 0.14 |
| rz | 0.04 | 0.04 | 0.04 | 0.06 | 0.09 | 1.00 | 0.04 |
| g | 0.05 | 0.03 | 0.07 | 0.03 | 0.05 | 0.03 | 1.00 |

## Cross-dim coupling, contact (energy normalised by the two diagonal entries; rows = noise dim)

| noise \ action | x | y | z | rx | ry | rz | g |
|---|---:|---:|---:|---:|---:|---:|---:|
| x | 1.00 | 0.05 | 0.08 | 0.03 | 0.04 | 0.04 | 0.06 |
| y | 0.04 | 1.00 | 0.05 | 0.06 | 0.05 | 0.06 | 0.05 |
| z | 0.12 | 0.08 | 1.00 | 0.05 | 0.05 | 0.05 | 0.20 |
| rx | 0.04 | 0.08 | 0.05 | 1.00 | 0.12 | 0.13 | 0.07 |
| ry | 0.05 | 0.08 | 0.06 | 0.12 | 1.00 | 0.17 | 0.08 |
| rz | 0.04 | 0.07 | 0.04 | 0.09 | 0.13 | 1.00 | 0.08 |
| g | 0.04 | 0.03 | 0.05 | 0.04 | 0.05 | 0.05 | 1.00 |

## Spearman with the sample spread

dim_diag +0.18 | xyz_diag -0.23 | grip_cross -0.10 | same_row +0.11 | near2 +0.21 | far5 -0.31 | gain +0.77 | nonlin -0.12 | eff_rank -0.65
