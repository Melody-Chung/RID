# Frozen direction noise transfer

- Source probe: `runs/noise_action_map/direction_templates/elements/probe/probe.npz`
- Source SHA256: `48f3d6733a86974727ad4f07c9901a1882d8b11c7bd7b2fb400f2331b0fd2db9`
- Frozen templates: `z_direction - z_none, matched by training state and method`; `arithmetic mean over training states, separately per direction and alpha`
- Task: `open_the_middle_drawer_of_the_cabinet`; same training/test task: True
- Test: 24 states, 6 episodes, 4032 cases
- Elapsed: 70.35 minutes
- Target-state inversions: **0**
- Held-out init indices: [13, 14, 15, 16, 17, 18]
- Test rollouts follow the base policy; all branches start from the same snapshot.
- Hit = dominant signed displacement axis matches the request, with motion >0.1 mm.
- Random control matches the correct template's L2 norm; shuffled control rotates direction labels.
- Naive control (when present) pushes only the noise dims aligned with the asked action dims, scaled to the template's norm on those dims: no inversion at all.
- Confidence intervals resample whole episodes; one episode is a smoke test only.

| Method | Alpha | Cases | Direction hit | Projected cm | Relative to direct | Action align cos | Action MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.25 | 336 | 0.0% | 0.000 | 0.000 | 0.000 | 4.848e-02 |
| baseline | 0.5 | 336 | 0.0% | 0.000 | 0.000 | 0.000 | 7.139e-02 |
| direct | 0.25 | 336 | 92.9% | 2.851 | 1.000 | 0.899 | 0.000e+00 |
| direct | 0.5 | 336 | 92.9% | 5.669 | 1.000 | 0.899 | 0.000e+00 |
| transfer | 0.25 | 336 | 92.6% | 3.052 | 1.070 | 0.910 | 5.193e-03 |
| transfer | 0.5 | 336 | 92.6% | 6.128 | 1.081 | 0.914 | 7.593e-03 |
| naive | 0.25 | 336 | 92.6% | 2.440 | 0.858 | 0.964 | 6.060e-03 |
| naive | 0.5 | 336 | 92.6% | 4.775 | 0.845 | 0.969 | 1.377e-02 |
| shuffled | 0.25 | 336 | 2.1% | -0.114 | -0.041 | 0.001 | 9.307e-02 |
| shuffled | 0.5 | 336 | 2.1% | -0.191 | -0.035 | 0.004 | 1.439e-01 |
| random | 0.25 | 336 | 14.9% | 0.030 | 0.010 | 0.053 | 4.886e-02 |
| random | 0.5 | 336 | 13.1% | -0.007 | -0.001 | -0.007 | 7.247e-02 |

## Per direction

Action align cos = cosine between the mean executed-step action change (vs. baseline) and the requested 7-D direction; 1 = the decoded actions move exactly that way.

| Arm | Direction | Group | Cases | Hit | Action align cos | Action proj |
|---|---|---|---:|---:|---:|---:|
| transfer | +x | translation | 48 | 100.0% | 0.994 | 0.391 |
| transfer | -x | translation | 48 | 100.0% | 0.991 | 0.446 |
| transfer | +y | translation | 48 | 100.0% | 0.988 | 0.411 |
| transfer | -y | translation | 48 | 100.0% | 0.993 | 0.390 |
| transfer | +z | translation | 48 | 100.0% | 0.995 | 0.382 |
| transfer | -z | translation | 48 | 100.0% | 0.996 | 0.390 |
| transfer | +rx | rotation | 48 | 100.0% | 0.993 | 0.368 |
| transfer | -rx | rotation | 48 | 100.0% | 0.989 | 0.401 |
| transfer | +ry | rotation | 48 | 100.0% | 0.998 | 0.386 |
| transfer | -ry | rotation | 48 | 100.0% | 0.998 | 0.383 |
| transfer | +rz | rotation | 48 | 100.0% | 0.986 | 0.389 |
| transfer | -rz | rotation | 48 | 100.0% | 0.969 | 0.385 |
| transfer | +g | gripper | 48 | 95.8% | 0.999 | 1.792 |
| transfer | -g | gripper | 48 | 0.0% | -0.122 | -0.000 |
| naive | +x | translation | 48 | 100.0% | 0.970 | 0.330 |
| naive | -x | translation | 48 | 100.0% | 0.941 | 0.412 |
| naive | +y | translation | 48 | 100.0% | 0.974 | 0.325 |
| naive | -y | translation | 48 | 100.0% | 0.986 | 0.362 |
| naive | +z | translation | 48 | 100.0% | 0.989 | 0.311 |
| naive | -z | translation | 48 | 100.0% | 0.990 | 0.254 |
| naive | +rx | rotation | 48 | 100.0% | 0.986 | 0.301 |
| naive | -rx | rotation | 48 | 100.0% | 0.970 | 0.342 |
| naive | +ry | rotation | 48 | 100.0% | 0.996 | 0.343 |
| naive | -ry | rotation | 48 | 100.0% | 0.997 | 0.330 |
| naive | +rz | rotation | 48 | 100.0% | 0.894 | 0.403 |
| naive | -rz | rotation | 48 | 100.0% | 0.956 | 0.310 |
| naive | +g | gripper | 48 | 95.8% | 1.000 | 1.693 |
| naive | -g | gripper | 48 | 0.0% | 0.883 | 0.005 |
| shuffled | +x | translation | 48 | 0.0% | -0.031 | -0.010 |
| shuffled | -x | translation | 48 | 0.0% | -0.024 | -0.008 |
| shuffled | +y | translation | 48 | 0.0% | -0.005 | -0.002 |
| shuffled | -y | translation | 48 | 0.0% | -0.020 | -0.008 |
| shuffled | +z | translation | 48 | 0.0% | 0.008 | 0.001 |
| shuffled | -z | translation | 48 | 0.0% | -0.021 | -0.008 |
| shuffled | +rx | rotation | 48 | 0.0% | -0.005 | -0.002 |
| shuffled | -rx | rotation | 48 | 0.0% | 0.003 | 0.002 |
| shuffled | +ry | rotation | 48 | 0.0% | -0.013 | -0.004 |
| shuffled | -ry | rotation | 48 | 0.0% | 0.003 | 0.006 |
| shuffled | +rz | rotation | 48 | 25.0% | 0.004 | 0.005 |
| shuffled | -rz | rotation | 48 | 4.2% | 0.145 | 0.000 |
| shuffled | +g | gripper | 48 | 0.0% | -0.002 | -0.001 |
| shuffled | -g | gripper | 48 | 0.0% | -0.005 | -0.002 |
| random | +x | translation | 48 | 27.1% | 0.169 | 0.004 |
| random | -x | translation | 48 | 16.7% | -0.071 | -0.002 |
| random | +y | translation | 48 | 10.4% | 0.015 | 0.000 |
| random | -y | translation | 48 | 16.7% | 0.141 | 0.005 |
| random | +z | translation | 48 | 6.2% | 0.036 | 0.001 |
| random | -z | translation | 48 | 16.7% | 0.058 | 0.001 |
| random | +rx | rotation | 48 | 12.5% | 0.009 | 0.002 |
| random | -rx | rotation | 48 | 10.4% | -0.030 | -0.004 |
| random | +ry | rotation | 48 | 22.9% | 0.020 | 0.000 |
| random | -ry | rotation | 48 | 31.2% | 0.077 | 0.003 |
| random | +rz | rotation | 48 | 10.4% | -0.022 | -0.001 |
| random | -rz | rotation | 48 | 14.6% | -0.066 | -0.001 |
| random | +g | gripper | 48 | 0.0% | -0.004 | -0.000 |
| random | -g | gripper | 48 | 0.0% | -0.011 | 0.000 |
| direct | +x | translation | 48 | 100.0% | 1.000 | 0.366 |
| direct | -x | translation | 48 | 100.0% | 1.000 | 0.375 |
| direct | +y | translation | 48 | 100.0% | 1.000 | 0.375 |
| direct | -y | translation | 48 | 100.0% | 1.000 | 0.375 |
| direct | +z | translation | 48 | 100.0% | 1.000 | 0.375 |
| direct | -z | translation | 48 | 100.0% | 1.000 | 0.375 |
| direct | +rx | rotation | 48 | 100.0% | 1.000 | 0.375 |
| direct | -rx | rotation | 48 | 100.0% | 1.000 | 0.375 |
| direct | +ry | rotation | 48 | 100.0% | 1.000 | 0.375 |
| direct | -ry | rotation | 48 | 100.0% | 1.000 | 0.375 |
| direct | +rz | rotation | 48 | 100.0% | 1.000 | 0.375 |
| direct | -rz | rotation | 48 | 100.0% | 1.000 | 0.375 |
| direct | +g | gripper | 48 | 100.0% | 1.000 | 2.001 |
| direct | -g | gripper | 48 | 0.0% | -0.417 | -0.001 |

## Interpretation

Transfer substantially outperforming the shuffled and random controls supports usable direction noise transfer within these test states. Relative projection near 1 approaches the direct-action reference. Task completion and transfer to other tasks are separate measurements.
Frozen means use only the source probe. No test displacement, reference action, or test noise is used to fit, scale, select, or update a template.
