# `vlm_command`-once-weak: one call per grasp from a weak GPT model, noise vs residual

Weak model: gpt-5.6-luna (effort low); Astra: gpt-6.3-astra (medium), same starts. Design and rule: `experiments/gripper_commands/vlm_command/DESIGN_once_weak.md`.

| commander | arm | all | far (10–15 cm) | 5 cm | soup (46), far | ketchup (58), far | close / open / none | start step (median) | hand above object then (cm) | closed on nothing |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| none | π0 alone | 33/72 = **0.46** [0.35, 0.57] | 22/48 = **0.46** [0.33, 0.60] | 0.46 | 0.83 | 0.08 | 0 / 0 / 72 | – | – | 0.04 |
| none | close at step 0, noise | 52/72 = **0.72** [0.61, 0.81] | 32/48 = **0.67** [0.53, 0.78] | 0.83 | 0.88 | 0.46 | 72 / 0 / 0 | 0.0 | 10.1 | 0.00 |
| none | close at step 0, residual | 31/72 = **0.43** [0.32, 0.55] | 8/48 = **0.17** [0.09, 0.30] | 0.96 | 0.00 | 0.33 | 72 / 0 / 0 | 0.0 | 10.1 | 0.51 |
| weak | one call (positions), noise | 52/72 = **0.72** [0.61, 0.81] | 32/48 = **0.67** [0.53, 0.78] | 0.83 | 0.88 | 0.46 | 72 / 0 / 0 | 0.0 | 10.1 | 0.00 |
| weak | one call (positions), residual | 40/72 = **0.56** [0.44, 0.66] | 23/48 = **0.48** [0.34, 0.62] | 0.71 | 0.79 | 0.17 | 43 / 0 / 29 | 20.0 | 3.9 | 0.12 |
| weak | one call (images only), noise | 52/72 = **0.72** [0.61, 0.81] | 32/48 = **0.67** [0.53, 0.78] | 0.83 | 0.88 | 0.46 | 72 / 0 / 0 | 0.0 | 10.1 | 0.00 |
| weak | one call (images only), residual | 43/72 = **0.60** [0.48, 0.70] | 26/48 = **0.54** [0.40, 0.67] | 0.71 | 0.79 | 0.29 | 53 / 0 / 19 | 20.0 | 4.1 | 0.14 |
| Astra | one call (positions), noise | 52/72 = **0.72** [0.61, 0.81] | 32/48 = **0.67** [0.53, 0.78] | 0.83 | 0.88 | 0.46 | 72 / 0 / 0 | 0.0 | 9.8 | 0.00 |
| Astra | one call (positions), residual | 48/72 = **0.67** [0.55, 0.76] | 28/48 = **0.58** [0.44, 0.71] | 0.83 | 0.83 | 0.33 | 72 / 0 / 0 | 20.0 | 4.0 | 0.18 |
| Astra | one call (images only), noise | 52/72 = **0.72** [0.61, 0.81] | 32/48 = **0.67** [0.53, 0.78] | 0.83 | 0.88 | 0.46 | 72 / 0 / 0 | 0.0 | 10.1 | 0.00 |
| Astra | one call (images only), residual | 48/72 = **0.67** [0.55, 0.76] | 30/48 = **0.62** [0.48, 0.75] | 0.75 | 0.83 | 0.42 | 72 / 0 / 0 | 18.0 | 4.0 | 0.17 |

## Primary: weak model, far starts

| noise − residual | n | noise | residual | difference [95 %] | only noise / only residual | p (Holm) | verdict |
|---|---:|---:|---:|---|---:|---:|---|
| positions | 48 | 0.67 | 0.48 | +0.19 [+0.04, +0.33] | 11 / 2 | 0.0449 | **noise > residual** |
| images only | 48 | 0.67 | 0.54 | +0.12 [-0.04, +0.31] | 10 / 4 | 0.18 | **no difference shown** |

## Secondary (not corrected)

| first − second | starts | n | first | second | difference [95 %] | only first / second | p |
|---|---|---:|---:|---:|---|---:|---:|
| weak, one call (positions), noise − weak, one call (positions), residual | all | 72 | 0.72 | 0.56 | +0.17 [+0.04, +0.31] | 15 / 3 | 0.00754 |
| weak, one call (positions), noise − weak, one call (positions), residual | far | 48 | 0.67 | 0.48 | +0.19 [+0.04, +0.33] | 11 / 2 | 0.0225 |
| weak, one call (positions), noise − weak, one call (positions), residual | 5 cm | 24 | 0.83 | 0.71 | +0.12 [-0.04, +0.29] | 4 / 1 | 0.375 |
| weak, one call (positions), noise − weak, one call (positions), residual | far, soup | 24 | 0.88 | 0.79 | +0.08 [+0.00, +0.21] | 2 / 0 | 0.5 |
| weak, one call (positions), noise − weak, one call (positions), residual | far, ketchup | 24 | 0.46 | 0.17 | +0.29 [+0.04, +0.58] | 9 / 2 | 0.0654 |
| weak, one call (images only), noise − weak, one call (images only), residual | all | 72 | 0.72 | 0.60 | +0.12 [-0.03, +0.28] | 15 / 6 | 0.0784 |
| weak, one call (images only), noise − weak, one call (images only), residual | far | 48 | 0.67 | 0.54 | +0.12 [-0.04, +0.31] | 10 / 4 | 0.18 |
| weak, one call (images only), noise − weak, one call (images only), residual | 5 cm | 24 | 0.83 | 0.71 | +0.12 [-0.08, +0.33] | 5 / 2 | 0.453 |
| weak, one call (images only), noise − weak, one call (images only), residual | far, soup | 24 | 0.88 | 0.79 | +0.08 [+0.00, +0.21] | 2 / 0 | 0.5 |
| weak, one call (images only), noise − weak, one call (images only), residual | far, ketchup | 24 | 0.46 | 0.29 | +0.17 [-0.17, +0.50] | 8 / 4 | 0.388 |
| weak, one call (positions), noise − Astra, one call (positions), noise | all | 72 | 0.72 | 0.72 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (positions), noise − Astra, one call (positions), noise | far | 48 | 0.67 | 0.67 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (positions), noise − Astra, one call (positions), noise | 5 cm | 24 | 0.83 | 0.83 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (positions), noise − Astra, one call (positions), noise | far, soup | 24 | 0.88 | 0.88 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (positions), noise − Astra, one call (positions), noise | far, ketchup | 24 | 0.46 | 0.46 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (positions), residual − Astra, one call (positions), residual | all | 72 | 0.56 | 0.67 | -0.11 [-0.18, -0.06] | 1 / 9 | 0.0215 |
| weak, one call (positions), residual − Astra, one call (positions), residual | far | 48 | 0.48 | 0.58 | -0.10 [-0.19, -0.02] | 0 / 5 | 0.0625 |
| weak, one call (positions), residual − Astra, one call (positions), residual | 5 cm | 24 | 0.71 | 0.83 | -0.12 [-0.29, +0.04] | 1 / 4 | 0.375 |
| weak, one call (positions), residual − Astra, one call (positions), residual | far, soup | 24 | 0.79 | 0.83 | -0.04 [-0.12, +0.00] | 0 / 1 | 1 |
| weak, one call (positions), residual − Astra, one call (positions), residual | far, ketchup | 24 | 0.17 | 0.33 | -0.17 [-0.29, -0.04] | 0 / 4 | 0.125 |
| weak, one call (images only), noise − Astra, one call (images only), noise | all | 72 | 0.72 | 0.72 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (images only), noise − Astra, one call (images only), noise | far | 48 | 0.67 | 0.67 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (images only), noise − Astra, one call (images only), noise | 5 cm | 24 | 0.83 | 0.83 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (images only), noise − Astra, one call (images only), noise | far, soup | 24 | 0.88 | 0.88 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (images only), noise − Astra, one call (images only), noise | far, ketchup | 24 | 0.46 | 0.46 | +0.00 [+0.00, +0.00] | 0 / 0 | 1 |
| weak, one call (images only), residual − Astra, one call (images only), residual | all | 72 | 0.60 | 0.67 | -0.07 [-0.18, +0.03] | 5 / 10 | 0.302 |
| weak, one call (images only), residual − Astra, one call (images only), residual | far | 48 | 0.54 | 0.62 | -0.08 [-0.19, +0.02] | 2 / 6 | 0.289 |
| weak, one call (images only), residual − Astra, one call (images only), residual | 5 cm | 24 | 0.71 | 0.75 | -0.04 [-0.25, +0.17] | 3 / 4 | 1 |
| weak, one call (images only), residual − Astra, one call (images only), residual | far, soup | 24 | 0.79 | 0.83 | -0.04 [-0.12, +0.00] | 0 / 1 | 1 |
| weak, one call (images only), residual − Astra, one call (images only), residual | far, ketchup | 24 | 0.29 | 0.42 | -0.12 [-0.33, +0.08] | 2 / 5 | 0.453 |
| weak, one call (positions), noise − π0 alone | all | 72 | 0.72 | 0.46 | +0.26 [+0.14, +0.40] | 20 / 1 | 2.1e-05 |
| weak, one call (positions), noise − π0 alone | far | 48 | 0.67 | 0.46 | +0.21 [+0.08, +0.35] | 11 / 1 | 0.00635 |
| weak, one call (positions), noise − π0 alone | 5 cm | 24 | 0.83 | 0.46 | +0.38 [+0.21, +0.58] | 9 / 0 | 0.00391 |
| weak, one call (positions), noise − π0 alone | far, soup | 24 | 0.88 | 0.83 | +0.04 [+0.00, +0.12] | 1 / 0 | 1 |
| weak, one call (positions), noise − π0 alone | far, ketchup | 24 | 0.46 | 0.08 | +0.38 [+0.17, +0.62] | 10 / 1 | 0.0117 |
| weak, one call (positions), residual − π0 alone | all | 72 | 0.56 | 0.46 | +0.10 [+0.00, +0.21] | 9 / 2 | 0.0654 |
| weak, one call (positions), residual − π0 alone | far | 48 | 0.48 | 0.46 | +0.02 [-0.06, +0.10] | 3 / 2 | 1 |
| weak, one call (positions), residual − π0 alone | 5 cm | 24 | 0.71 | 0.46 | +0.25 [+0.08, +0.42] | 6 / 0 | 0.0312 |
| weak, one call (positions), residual − π0 alone | far, soup | 24 | 0.79 | 0.83 | -0.04 [-0.12, +0.00] | 0 / 1 | 1 |
| weak, one call (positions), residual − π0 alone | far, ketchup | 24 | 0.17 | 0.08 | +0.08 [-0.08, +0.25] | 3 / 1 | 0.625 |
| weak, one call (images only), noise − π0 alone | all | 72 | 0.72 | 0.46 | +0.26 [+0.14, +0.40] | 20 / 1 | 2.1e-05 |
| weak, one call (images only), noise − π0 alone | far | 48 | 0.67 | 0.46 | +0.21 [+0.08, +0.35] | 11 / 1 | 0.00635 |
| weak, one call (images only), noise − π0 alone | 5 cm | 24 | 0.83 | 0.46 | +0.38 [+0.21, +0.58] | 9 / 0 | 0.00391 |
| weak, one call (images only), noise − π0 alone | far, soup | 24 | 0.88 | 0.83 | +0.04 [+0.00, +0.12] | 1 / 0 | 1 |
| weak, one call (images only), noise − π0 alone | far, ketchup | 24 | 0.46 | 0.08 | +0.38 [+0.17, +0.62] | 10 / 1 | 0.0117 |
| weak, one call (images only), residual − π0 alone | all | 72 | 0.60 | 0.46 | +0.14 [+0.04, +0.25] | 12 / 2 | 0.0129 |
| weak, one call (images only), residual − π0 alone | far | 48 | 0.54 | 0.46 | +0.08 [-0.04, +0.21] | 6 / 2 | 0.289 |
| weak, one call (images only), residual − π0 alone | 5 cm | 24 | 0.71 | 0.46 | +0.25 [+0.08, +0.42] | 6 / 0 | 0.0312 |
| weak, one call (images only), residual − π0 alone | far, soup | 24 | 0.79 | 0.83 | -0.04 [-0.12, +0.00] | 0 / 1 | 1 |
| weak, one call (images only), residual − π0 alone | far, ketchup | 24 | 0.29 | 0.08 | +0.21 [+0.00, +0.42] | 6 / 1 | 0.125 |

Gap change = (noise − residual) with the weak model minus the same gap with Astra, far starts:
- positions: +0.10 [+0.02, +0.19] (n = 48)
- images only: +0.08 [-0.02, +0.19] (n = 48)

Checks: first un-pushed chunk against the Astra run, max |Δa| = 0.0e+00; setup failures 0 rows; 288 calls, median 5.8 s, failed 0.
