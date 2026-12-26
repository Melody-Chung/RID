# Frozen direction noise transfer

- Source probe: `runs/noise_action_map/direction_templates/elements/probe/probe.npz`
- Source SHA256: `48f3d6733a86974727ad4f07c9901a1882d8b11c7bd7b2fb400f2331b0fd2db9`
- Frozen templates: `z_direction - z_none, matched by training state and method`; `arithmetic mean over training states, separately per direction and alpha`
- Task: `open_the_middle_drawer_of_the_cabinet`; same training/test task: True
- Test: 50 states, 13 episodes, 7000 cases
- Elapsed: 118.07 minutes
- Target-state inversions: **0**
- Held-out init indices: [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
- Test rollouts follow the base policy; all branches start from the same snapshot.
- Hit = dominant signed displacement axis matches the request, with motion >0.1 mm.
- Random control matches the correct template's L2 norm; shuffled control rotates direction labels.
- Confidence intervals resample whole episodes; one episode is a smoke test only.

| Method | Alpha | Cases | Direction hit | Projected cm | Relative to direct | Action align cos | Action MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.25 | 700 | 0.0% | 0.000 | 0.000 | 0.000 | 4.848e-02 |
| baseline | 0.5 | 700 | 0.0% | 0.000 | 0.000 | 0.000 | 7.138e-02 |
| direct | 0.25 | 700 | 92.9% | 2.858 | 1.000 | 0.911 | 0.000e+00 |
| direct | 0.5 | 700 | 92.9% | 5.681 | 1.000 | 0.911 | 0.000e+00 |
| transfer | 0.25 | 700 | 92.6% | 3.090 | 1.081 | 0.909 | 5.259e-03 |
| transfer | 0.5 | 700 | 92.6% | 6.232 | 1.096 | 0.912 | 7.611e-03 |
| shuffled | 0.25 | 700 | 2.1% | -0.124 | -0.043 | -0.000 | 9.346e-02 |
| shuffled | 0.5 | 700 | 2.1% | -0.202 | -0.036 | 0.004 | 1.448e-01 |
| random | 0.25 | 700 | 13.6% | 0.010 | 0.003 | 0.010 | 4.892e-02 |
| random | 0.5 | 700 | 13.7% | -0.002 | -0.000 | 0.003 | 7.248e-02 |

## Per direction

Action align cos = cosine between the mean executed-step action change (vs. baseline) and the requested 7-D direction; 1 = the decoded actions move exactly that way.

| Arm | Direction | Group | Cases | Hit | Action align cos | Action proj |
|---|---|---|---:|---:|---:|---:|
| transfer | +x | translation | 100 | 100.0% | 0.992 | 0.393 |
| transfer | -x | translation | 100 | 100.0% | 0.991 | 0.446 |
| transfer | +y | translation | 100 | 100.0% | 0.990 | 0.422 |
| transfer | -y | translation | 100 | 100.0% | 0.992 | 0.392 |
| transfer | +z | translation | 100 | 100.0% | 0.995 | 0.382 |
| transfer | -z | translation | 100 | 100.0% | 0.996 | 0.409 |
| transfer | +rx | rotation | 100 | 100.0% | 0.992 | 0.373 |
| transfer | -rx | rotation | 100 | 100.0% | 0.988 | 0.408 |
| transfer | +ry | rotation | 100 | 100.0% | 0.998 | 0.389 |
| transfer | -ry | rotation | 100 | 100.0% | 0.998 | 0.386 |
| transfer | +rz | rotation | 100 | 100.0% | 0.985 | 0.389 |
| transfer | -rz | rotation | 100 | 100.0% | 0.970 | 0.399 |
| transfer | +g | gripper | 100 | 96.0% | 1.000 | 1.748 |
| transfer | -g | gripper | 100 | 0.0% | -0.144 | -0.000 |
| shuffled | +x | translation | 100 | 0.0% | -0.021 | -0.007 |
| shuffled | -x | translation | 100 | 0.0% | -0.015 | -0.005 |
| shuffled | +y | translation | 100 | 0.0% | -0.013 | -0.004 |
| shuffled | -y | translation | 100 | 0.0% | -0.027 | -0.011 |
| shuffled | +z | translation | 100 | 0.0% | -0.000 | -0.002 |
| shuffled | -z | translation | 100 | 0.0% | -0.016 | -0.006 |
| shuffled | +rx | rotation | 100 | 0.0% | -0.005 | -0.003 |
| shuffled | -rx | rotation | 100 | 0.0% | 0.002 | 0.001 |
| shuffled | +ry | rotation | 100 | 0.0% | 0.002 | 0.002 |
| shuffled | -ry | rotation | 100 | 0.0% | 0.001 | 0.005 |
| shuffled | +rz | rotation | 100 | 24.0% | 0.003 | 0.005 |
| shuffled | -rz | rotation | 100 | 6.0% | 0.123 | 0.000 |
| shuffled | +g | gripper | 100 | 0.0% | -0.002 | -0.001 |
| shuffled | -g | gripper | 100 | 0.0% | -0.006 | -0.002 |
| random | +x | translation | 100 | 24.0% | 0.108 | 0.003 |
| random | -x | translation | 100 | 20.0% | -0.082 | -0.004 |
| random | +y | translation | 100 | 11.0% | 0.014 | 0.001 |
| random | -y | translation | 100 | 13.0% | 0.075 | 0.003 |
| random | +z | translation | 100 | 7.0% | -0.046 | -0.001 |
| random | -z | translation | 100 | 20.0% | 0.048 | 0.001 |
| random | +rx | rotation | 100 | 9.0% | 0.010 | 0.001 |
| random | -rx | rotation | 100 | 6.0% | -0.043 | -0.004 |
| random | +ry | rotation | 100 | 21.0% | -0.028 | -0.001 |
| random | -ry | rotation | 100 | 30.0% | 0.040 | 0.001 |
| random | +rz | rotation | 100 | 13.0% | 0.026 | 0.002 |
| random | -rz | rotation | 100 | 17.0% | -0.018 | 0.001 |
| random | +g | gripper | 100 | 0.0% | -0.009 | -0.000 |
| random | -g | gripper | 100 | 0.0% | -0.008 | -0.000 |
| direct | +x | translation | 100 | 100.0% | 1.000 | 0.366 |
| direct | -x | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +y | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -y | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +z | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -z | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +rx | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -rx | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +ry | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -ry | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +rz | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -rz | rotation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +g | gripper | 100 | 100.0% | 1.000 | 2.001 |
| direct | -g | gripper | 100 | 0.0% | -0.240 | -0.001 |

## Interpretation

Transfer substantially outperforming the shuffled and random controls supports usable direction noise transfer within these test states. Relative projection near 1 approaches the direct-action reference. Task completion and transfer to other tasks are separate measurements.
Frozen means use only the source probe. No test displacement, reference action, or test noise is used to fit, scale, select, or update a template.
