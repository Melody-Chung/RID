# `vlm_command`-once: one Astra call per grasp, noise vs residual

Design and rule: `experiments/gripper_commands/vlm_command/DESIGN_once.md`.

| arm | all | 5 cm | 10 cm | 15 cm | task 46 | task 58 | close / open / none | start step (median) | hand above object then (cm) | closed on nothing | \|z\|²/n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| π0 alone | 33/72 = **0.46** [0.35, 0.57] | 0.46 | 0.50 | 0.42 | 0.86 | 0.06 | 0 / 0 / 72 | – | – | 0.04 | 1.00 |
| close at step 0, noise | 52/72 = **0.72** [0.61, 0.81] | 0.83 | 0.75 | 0.58 | 0.89 | 0.56 | 72 / 0 / 0 | 0.0 | 10.1 | 0.00 | 1.20 |
| close at step 0, residual | 31/72 = **0.43** [0.32, 0.55] | 0.96 | 0.33 | 0.00 | 0.31 | 0.56 | 72 / 0 / 0 | 0.0 | 10.1 | 0.51 | 1.00 |
| one call (positions), noise | 52/72 = **0.72** [0.61, 0.81] | 0.83 | 0.75 | 0.58 | 0.89 | 0.56 | 72 / 0 / 0 | 0.0 | 9.8 | 0.00 | 1.20 |
| one call (positions), residual | 48/72 = **0.67** [0.55, 0.76] | 0.83 | 0.62 | 0.54 | 0.86 | 0.47 | 72 / 0 / 0 | 20.0 | 4.0 | 0.18 | 1.00 |
| one call (images only), noise | 52/72 = **0.72** [0.61, 0.81] | 0.83 | 0.75 | 0.58 | 0.89 | 0.56 | 72 / 0 / 0 | 0.0 | 10.1 | 0.00 | 1.20 |
| one call (images only), residual | 48/72 = **0.67** [0.55, 0.76] | 0.75 | 0.62 | 0.62 | 0.86 | 0.47 | 72 / 0 / 0 | 18.0 | 4.0 | 0.17 | 1.00 |

## Primary: far starts (10 and 15 cm)

| noise arm − residual arm | n | noise | residual | difference [95 %] | only noise / only residual | p (Holm) | verdict |
|---|---:|---:|---:|---|---:|---:|---|
| once_pos_noise-once_pos_resid | 48 | 0.67 | 0.58 | +0.08 [-0.08, +0.27] | 9 / 5 | 0.848 | **no difference shown** |
| once_img_noise-once_img_resid | 48 | 0.67 | 0.62 | +0.04 [-0.12, +0.21] | 7 / 5 | 0.848 | **no difference shown** |

## Secondary (not corrected)

| first − second | starts | n | first | second | difference [95 %] | only first / second | p |
|---|---|---:|---:|---:|---|---:|---:|
| one call (positions), noise − one call (positions), residual | all | 72 | 0.72 | 0.67 | +0.06 [-0.07, +0.18] | 10 / 6 | 0.454 |
| one call (positions), noise − one call (positions), residual | far | 48 | 0.67 | 0.58 | +0.08 [-0.08, +0.27] | 9 / 5 | 0.424 |
| one call (positions), noise − one call (positions), residual | 5 cm | 24 | 0.83 | 0.83 | +0.00 [-0.12, +0.12] | 1 / 1 | 1 |
| one call (positions), noise − one call (positions), residual | far, task 46 | 24 | 0.88 | 0.83 | +0.04 [+0.00, +0.12] | 1 / 0 | 1 |
| one call (positions), noise − one call (positions), residual | far, task 58 | 24 | 0.46 | 0.33 | +0.12 [-0.21, +0.46] | 8 / 5 | 0.581 |
| one call (images only), noise − one call (images only), residual | all | 72 | 0.72 | 0.67 | +0.06 [-0.10, +0.21] | 11 / 7 | 0.481 |
| one call (images only), noise − one call (images only), residual | far | 48 | 0.67 | 0.62 | +0.04 [-0.12, +0.21] | 7 / 5 | 0.774 |
| one call (images only), noise − one call (images only), residual | 5 cm | 24 | 0.83 | 0.75 | +0.08 [-0.12, +0.29] | 4 / 2 | 0.688 |
| one call (images only), noise − one call (images only), residual | far, task 46 | 24 | 0.88 | 0.83 | +0.04 [+0.00, +0.12] | 1 / 0 | 1 |
| one call (images only), noise − one call (images only), residual | far, task 58 | 24 | 0.46 | 0.42 | +0.04 [-0.29, +0.33] | 6 / 5 | 1 |
| close at step 0, noise − close at step 0, residual | all | 72 | 0.72 | 0.43 | +0.29 [+0.12, +0.44] | 26 / 5 | 0.000192 |
| close at step 0, noise − close at step 0, residual | far | 48 | 0.67 | 0.17 | +0.50 [+0.29, +0.69] | 26 / 2 | 3.03e-06 |
| close at step 0, noise − close at step 0, residual | 5 cm | 24 | 0.83 | 0.96 | -0.12 [-0.29, +0.00] | 0 / 3 | 0.25 |
| close at step 0, noise − close at step 0, residual | far, task 46 | 24 | 0.88 | 0.00 | +0.88 [+0.71, +1.00] | 21 / 0 | 9.54e-07 |
| close at step 0, noise − close at step 0, residual | far, task 58 | 24 | 0.46 | 0.33 | +0.12 [-0.08, +0.33] | 5 / 2 | 0.453 |
| one call (positions), noise − π0 alone | all | 72 | 0.72 | 0.46 | +0.26 [+0.14, +0.40] | 20 / 1 | 2.1e-05 |
| one call (positions), noise − π0 alone | far | 48 | 0.67 | 0.46 | +0.21 [+0.08, +0.35] | 11 / 1 | 0.00635 |
| one call (positions), noise − π0 alone | 5 cm | 24 | 0.83 | 0.46 | +0.38 [+0.21, +0.58] | 9 / 0 | 0.00391 |
| one call (positions), noise − π0 alone | far, task 46 | 24 | 0.88 | 0.83 | +0.04 [+0.00, +0.12] | 1 / 0 | 1 |
| one call (positions), noise − π0 alone | far, task 58 | 24 | 0.46 | 0.08 | +0.38 [+0.17, +0.62] | 10 / 1 | 0.0117 |
| one call (positions), residual − π0 alone | all | 72 | 0.67 | 0.46 | +0.21 [+0.10, +0.33] | 16 / 1 | 0.000275 |
| one call (positions), residual − π0 alone | far | 48 | 0.58 | 0.46 | +0.12 [+0.02, +0.25] | 7 / 1 | 0.0703 |
| one call (positions), residual − π0 alone | 5 cm | 24 | 0.83 | 0.46 | +0.38 [+0.17, +0.58] | 9 / 0 | 0.00391 |
| one call (positions), residual − π0 alone | far, task 46 | 24 | 0.83 | 0.83 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| one call (positions), residual − π0 alone | far, task 58 | 24 | 0.33 | 0.08 | +0.25 [+0.04, +0.46] | 7 / 1 | 0.0703 |
| one call (images only), noise − π0 alone | all | 72 | 0.72 | 0.46 | +0.26 [+0.14, +0.40] | 20 / 1 | 2.1e-05 |
| one call (images only), noise − π0 alone | far | 48 | 0.67 | 0.46 | +0.21 [+0.08, +0.35] | 11 / 1 | 0.00635 |
| one call (images only), noise − π0 alone | 5 cm | 24 | 0.83 | 0.46 | +0.38 [+0.21, +0.58] | 9 / 0 | 0.00391 |
| one call (images only), noise − π0 alone | far, task 46 | 24 | 0.88 | 0.83 | +0.04 [+0.00, +0.12] | 1 / 0 | 1 |
| one call (images only), noise − π0 alone | far, task 58 | 24 | 0.46 | 0.08 | +0.38 [+0.17, +0.62] | 10 / 1 | 0.0117 |
| one call (images only), residual − π0 alone | all | 72 | 0.67 | 0.46 | +0.21 [+0.08, +0.35] | 16 / 1 | 0.000275 |
| one call (images only), residual − π0 alone | far | 48 | 0.62 | 0.46 | +0.17 [+0.04, +0.31] | 9 / 1 | 0.0215 |
| one call (images only), residual − π0 alone | 5 cm | 24 | 0.75 | 0.46 | +0.29 [+0.12, +0.46] | 7 / 0 | 0.0156 |
| one call (images only), residual − π0 alone | far, task 46 | 24 | 0.83 | 0.83 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| one call (images only), residual − π0 alone | far, task 58 | 24 | 0.42 | 0.08 | +0.33 [+0.08, +0.58] | 9 / 1 | 0.0215 |

Checks: first un-pushed chunk equal across the arms of a start, max |Δa| = 0.0e+00; setup failures 0 rows; Astra 288 calls, median 6.1 s, failed 0.
