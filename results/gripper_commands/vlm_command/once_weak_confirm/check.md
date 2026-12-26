# `vlm_command`-confirm: post hoc checks

Computed from the raw rows, separately from `analyze_confirm.py`. Not part of the rule; p not corrected.

## Successes by object and height (24 starts per cell)

| arm | soup 10 cm | soup 15 cm | ketchup 10 cm | ketchup 15 cm |
|---|---:|---:|---:|---:|
| π0 alone | 22 | 19 | 4 | 1 |
| weak VLM, noise | 22 | 19 | 11 | 3 |
| weak VLM, residual | 22 | 19 | 3 | 2 |
| weak VLM, residual, must choose | 22 | 19 | 5 | 2 |
| no VLM, residual from step 24 | 22 | 19 | 5 | 4 |

Soup: all five arms have the same outcome at every start: True.

## Noise against each arm

| noise − | by the rule: only noise / only other | p | per scene (both heights summed): more with noise / with other | p | lifted ≥ 3 cm at any time: noise vs other | only noise / only other | p |
|---|---:|---:|---:|---:|---:|---:|---:|
| weak VLM, residual | 13 / 4 | 0.049 | 11 / 3 | 0.057 | 65 vs 52 | 18 / 5 | 0.0106 |
| weak VLM, residual, must choose | 11 / 4 | 0.118 | 10 / 3 | 0.092 | 65 vs 53 | 15 / 3 | 0.0075 |
| no VLM, residual from step 24 | 11 / 6 | 0.332 | 9 / 5 | 0.424 | 65 vs 52 | 16 / 3 | 0.0044 |
| π0 alone | 12 / 3 | 0.035 | 11 / 3 | 0.057 | 65 vs 49 | 18 / 2 | 0.0004 |

Primary test if one episode had gone the other way: 12 / 4: p = 0.077; 13 / 5: p = 0.096.

## Lifted ≥ 3 cm at some time, but not a success at step 64

| arm | episodes | object back below 3 cm by step 56 | gripper commanded open at step 56 |
|---|---:|---:|---:|
| π0 alone | 3 | 1 | 1 |
| weak VLM, noise | 10 | 5 | 6 |
| weak VLM, residual | 6 | 1 | 0 |
| weak VLM, residual, must choose | 5 | 3 | 0 |
| no VLM, residual from step 24 | 2 | 1 | 0 |
