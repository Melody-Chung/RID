# Frozen direction noise transfer

- Source probe: `runs/noise_action_map/direction_templates/elements/probe/probe.npz`
- Source SHA256: `48f3d6733a86974727ad4f07c9901a1882d8b11c7bd7b2fb400f2331b0fd2db9`
- Frozen templates: `z_direction - z_none, matched by training state and method`; `arithmetic mean over training states, separately per direction and alpha`
- Task: `KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet`; same training/test task: False
- Test: 50 states, 13 episodes, 7000 cases
- Elapsed: 93.53 minutes
- Target-state inversions: **0**
- Held-out init indices: [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
- Test rollouts follow the base policy; all branches start from the same snapshot.
- Hit = dominant signed displacement axis matches the request, with motion >0.1 mm.
- Random control matches the correct template's L2 norm; shuffled control rotates direction labels.
- Confidence intervals resample whole episodes; one episode is a smoke test only.

| Method | Alpha | Cases | Direction hit | Projected cm | Relative to direct | Action align cos | Action MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.25 | 700 | 0.0% | 0.000 | 0.000 | 0.000 | 4.843e-02 |
| baseline | 0.5 | 700 | 0.0% | 0.000 | 0.000 | 0.000 | 7.118e-02 |
| direct | 0.25 | 700 | 91.1% | 2.713 | 1.000 | 0.951 | 0.000e+00 |
| direct | 0.5 | 700 | 91.7% | 5.300 | 1.000 | 0.951 | 0.000e+00 |
| transfer | 0.25 | 700 | 91.9% | 3.130 | 1.165 | 0.885 | 1.232e-02 |
| transfer | 0.5 | 700 | 91.7% | 6.241 | 1.288 | 0.894 | 2.236e-02 |
| shuffled | 0.25 | 700 | 2.3% | -0.104 | 0.416 | -0.023 | 1.020e-01 |
| shuffled | 0.5 | 700 | 2.3% | -0.070 | -0.033 | -0.015 | 1.607e-01 |
| random | 0.25 | 700 | 13.0% | 0.011 | 0.004 | 0.007 | 5.194e-02 |
| random | 0.5 | 700 | 15.3% | 0.014 | -0.001 | 0.016 | 7.689e-02 |

## Per direction

Action align cos = cosine between the mean executed-step action change (vs. baseline) and the requested 7-D direction; 1 = the decoded actions move exactly that way.

| Arm | Direction | Group | Cases | Hit | Action align cos | Action proj |
|---|---|---|---:|---:|---:|---:|
| transfer | +x | translation | 100 | 100.0% | 0.945 | 0.422 |
| transfer | -x | translation | 100 | 99.0% | 0.975 | 0.503 |
| transfer | +y | translation | 100 | 99.0% | 0.968 | 0.440 |
| transfer | -y | translation | 100 | 98.0% | 0.954 | 0.398 |
| transfer | +z | translation | 100 | 99.0% | 0.984 | 0.497 |
| transfer | -z | translation | 100 | 88.0% | 0.980 | 0.405 |
| transfer | +rx | rotation | 100 | 100.0% | 0.967 | 0.338 |
| transfer | -rx | rotation | 100 | 100.0% | 0.947 | 0.430 |
| transfer | +ry | rotation | 100 | 100.0% | 0.983 | 0.366 |
| transfer | -ry | rotation | 100 | 100.0% | 0.990 | 0.331 |
| transfer | +rz | rotation | 100 | 100.0% | 0.949 | 0.557 |
| transfer | -rz | rotation | 100 | 100.0% | 0.902 | 0.398 |
| transfer | +g | gripper | 100 | 100.0% | 0.999 | 1.872 |
| transfer | -g | gripper | 100 | 2.0% | -0.086 | -0.000 |
| shuffled | +x | translation | 100 | 0.0% | -0.089 | -0.029 |
| shuffled | -x | translation | 100 | 0.0% | -0.025 | -0.013 |
| shuffled | +y | translation | 100 | 1.0% | -0.034 | -0.014 |
| shuffled | -y | translation | 100 | 5.0% | -0.078 | -0.029 |
| shuffled | +z | translation | 100 | 8.0% | 0.023 | 0.012 |
| shuffled | -z | translation | 100 | 6.0% | -0.085 | -0.044 |
| shuffled | +rx | rotation | 100 | 0.0% | -0.021 | -0.008 |
| shuffled | -rx | rotation | 100 | 0.0% | -0.004 | -0.002 |
| shuffled | +ry | rotation | 100 | 0.0% | 0.098 | 0.058 |
| shuffled | -ry | rotation | 100 | 0.0% | 0.079 | 0.030 |
| shuffled | +rz | rotation | 100 | 6.0% | -0.005 | -0.010 |
| shuffled | -rz | rotation | 100 | 2.0% | -0.119 | -0.000 |
| shuffled | +g | gripper | 100 | 1.0% | -0.004 | -0.002 |
| shuffled | -g | gripper | 100 | 3.0% | -0.002 | -0.001 |
| random | +x | translation | 100 | 23.0% | 0.095 | 0.005 |
| random | -x | translation | 100 | 20.0% | -0.068 | -0.004 |
| random | +y | translation | 100 | 24.0% | 0.033 | 0.002 |
| random | -y | translation | 100 | 14.0% | 0.068 | 0.004 |
| random | +z | translation | 100 | 8.0% | -0.041 | -0.001 |
| random | -z | translation | 100 | 18.0% | 0.093 | 0.003 |
| random | +rx | rotation | 100 | 10.0% | 0.001 | 0.001 |
| random | -rx | rotation | 100 | 3.0% | -0.037 | -0.003 |
| random | +ry | rotation | 100 | 16.0% | -0.011 | -0.002 |
| random | -ry | rotation | 100 | 19.0% | 0.013 | 0.001 |
| random | +rz | rotation | 100 | 18.0% | 0.027 | -0.000 |
| random | -rz | rotation | 100 | 21.0% | -0.017 | -0.001 |
| random | +g | gripper | 100 | 1.0% | -0.009 | -0.000 |
| random | -g | gripper | 100 | 3.0% | 0.012 | 0.000 |
| direct | +x | translation | 100 | 99.0% | 1.000 | 0.359 |
| direct | -x | translation | 100 | 99.0% | 1.000 | 0.375 |
| direct | +y | translation | 100 | 99.0% | 1.000 | 0.374 |
| direct | -y | translation | 100 | 98.0% | 1.000 | 0.375 |
| direct | +z | translation | 100 | 97.0% | 1.000 | 0.375 |
| direct | -z | translation | 100 | 89.0% | 1.000 | 0.372 |
| direct | +rx | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -rx | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +ry | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -ry | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +rz | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -rz | rotation | 100 | 99.0% | 1.000 | 0.375 |
| direct | +g | gripper | 100 | 100.0% | 1.000 | 1.999 |
| direct | -g | gripper | 100 | 0.0% | 0.320 | 0.001 |

## Interpretation

Transfer substantially outperforming the shuffled and random controls supports usable direction noise transfer within these test states. Relative projection near 1 approaches the direct-action reference. Task completion and transfer to other tasks are separate measurements.
Frozen means use only the source probe. No test displacement, reference action, or test noise is used to fit, scale, select, or update a template.
