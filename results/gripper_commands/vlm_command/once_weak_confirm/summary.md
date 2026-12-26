# `vlm_command`-confirm: the weak-VLM result on new starts

Weak model gpt-5.6-luna (effort low), one call per grasp, positions given, hand 10–15 cm above the object, seeds 122–145 (initial states 22–45, not used by `scripted_command` / `vlm_command`). Design and rules: `experiments/gripper_commands/vlm_command/DESIGN_once_weak_confirm.md`.

| arm | all | soup | ketchup | 10 cm | 15 cm | close / open / none | start step, median [quartiles] | hand above object then (cm) | closed on nothing |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| π0 alone | 46/96 = **0.48** [0.38, 0.58] | 0.85 | 0.10 | 0.54 | 0.42 | 0 / 0 / 96 | – | – | 0.00 |
| weak VLM, noise | 55/96 = **0.57** [0.47, 0.67] | 0.85 | 0.29 | 0.69 | 0.46 | 96 / 0 / 0 | 0 [0, 0] | 12.6 | 0.02 |
| weak VLM, residual | 46/96 = **0.48** [0.38, 0.58] | 0.85 | 0.10 | 0.52 | 0.44 | 54 / 0 / 42 | 25 [20, 28] | 3.8 | 0.15 |
| weak VLM, residual, must choose a time | 48/96 = **0.50** [0.40, 0.60] | 0.85 | 0.15 | 0.56 | 0.44 | 96 / 0 / 0 | 25 [20, 28] | 3.9 | 0.32 |
| no VLM: residual `close` from step 24 | 50/96 = **0.52** [0.42, 0.62] | 0.85 | 0.19 | 0.56 | 0.48 | 96 / 0 / 0 | 24 [24, 24] | 3.7 | 0.30 |

## 1. Primary: **confirmed**

| first − second | n | first | second | difference [95 %] | only first / only second | p |
|---|---:|---:|---:|---|---:|---:|
| weak VLM, noise − weak VLM, residual | 96 | 0.57 | 0.48 | +0.09 [+0.02, +0.18] | 13 / 4 | 0.049 |

## 2. Key secondary: **undecided**

| first − second | n | first | second | difference [95 %] | only first / only second | p |
|---|---:|---:|---:|---|---:|---:|
| weak VLM, noise − weak VLM, residual, must choose a time | 96 | 0.57 | 0.50 | +0.07 [-0.01, +0.16] | 11 / 4 | 0.118 |

## 3. Descriptive (not corrected)

| first − second | n | first | second | difference [95 %] | only first / only second | p |
|---|---:|---:|---:|---|---:|---:|
| weak VLM, noise − no VLM: residual `close` from step 24 | 96 | 0.57 | 0.52 | +0.05 [-0.03, +0.14] | 11 / 6 | 0.332 |
| weak VLM, residual, must choose a time − weak VLM, residual | 96 | 0.50 | 0.48 | +0.02 [-0.04, +0.09] | 6 / 4 | 0.754 |
| no VLM: residual `close` from step 24 − weak VLM, residual | 96 | 0.52 | 0.48 | +0.04 [-0.01, +0.10] | 6 / 2 | 0.289 |
| weak VLM, noise − π0 alone | 96 | 0.57 | 0.48 | +0.09 [+0.01, +0.18] | 12 / 3 | 0.0352 |
| weak VLM, residual − π0 alone | 96 | 0.48 | 0.48 | +0.00 [-0.03, +0.03] | 1 / 1 | 1 |
| weak VLM, residual, must choose a time − π0 alone | 96 | 0.50 | 0.48 | +0.02 [-0.04, +0.08] | 6 / 4 | 0.754 |
| no VLM: residual `close` from step 24 − π0 alone | 96 | 0.52 | 0.48 | +0.04 [-0.02, +0.10] | 7 / 3 | 0.344 |

By object and height:

| first − second | starts | n | first | second | difference [95 %] | only first / only second |
|---|---|---:|---:|---:|---|---:|
| weak VLM, noise − weak VLM, residual | soup | 48 | 0.85 | 0.85 | +0.00 [+0.00, +0.00] | 0 / 0 |
| weak VLM, noise − weak VLM, residual | ketchup | 48 | 0.29 | 0.10 | +0.19 [+0.04, +0.33] | 13 / 4 |
| weak VLM, noise − weak VLM, residual | 10 cm | 48 | 0.69 | 0.52 | +0.17 [+0.04, +0.29] | 10 / 2 |
| weak VLM, noise − weak VLM, residual | 15 cm | 48 | 0.46 | 0.44 | +0.02 [-0.06, +0.10] | 3 / 2 |
| weak VLM, noise − weak VLM, residual, must choose a time | soup | 48 | 0.85 | 0.85 | +0.00 [+0.00, +0.00] | 0 / 0 |
| weak VLM, noise − weak VLM, residual, must choose a time | ketchup | 48 | 0.29 | 0.15 | +0.15 [-0.02, +0.31] | 11 / 4 |
| weak VLM, noise − weak VLM, residual, must choose a time | 10 cm | 48 | 0.69 | 0.56 | +0.12 [+0.00, +0.27] | 9 / 3 |
| weak VLM, noise − weak VLM, residual, must choose a time | 15 cm | 48 | 0.46 | 0.44 | +0.02 [-0.04, +0.10] | 2 / 1 |
| weak VLM, noise − no VLM: residual `close` from step 24 | soup | 48 | 0.85 | 0.85 | +0.00 [+0.00, +0.00] | 0 / 0 |
| weak VLM, noise − no VLM: residual `close` from step 24 | ketchup | 48 | 0.29 | 0.19 | +0.10 [-0.06, +0.27] | 11 / 6 |
| weak VLM, noise − no VLM: residual `close` from step 24 | 10 cm | 48 | 0.69 | 0.56 | +0.12 [+0.00, +0.27] | 9 / 3 |
| weak VLM, noise − no VLM: residual `close` from step 24 | 15 cm | 48 | 0.46 | 0.48 | -0.02 [-0.10, +0.06] | 2 / 3 |

Split by the weak model's answer on the residual route with the old prompt (post hoc, as in ONCE_WEAK):

| answer | n | noise | residual | residual, must choose | π0 alone |
|---|---:|---:|---:|---:|---:|
| none | 42 | 0.55 | 0.45 | 0.48 | 0.45 |
| close | 54 | 0.59 | 0.50 | 0.52 | 0.50 |

Checks: first un-pushed chunk equal across the arms of a start, max |Δa| = 0.0e+00; setup failures 0 rows; 288 calls (gpt-5.6-luna), failed 0; answers on the noise route: close@0.
