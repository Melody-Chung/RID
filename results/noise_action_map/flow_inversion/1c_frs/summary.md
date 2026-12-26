# Frozen direction noise transfer

- Source probe: `runs/noise_action_map/flow_inversion/1a_probe/probe.npz`
- Source SHA256: `c225eae61b2609bf6088d95fff14f1e26ff1d5d2695bd0606b9a12952f34d038`
- Frozen templates: `z_direction - z_none, matched by training state and method`; `arithmetic mean over training states, separately per direction and alpha`
- Task: `open_the_middle_drawer_of_the_cabinet`; same training/test task: True
- Test: 50 states, 13 episodes, 3000 cases
- Elapsed: 52.82 minutes
- Target-state inversions: **0**
- Held-out init indices: [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
- Test rollouts follow the base policy; all branches start from the same snapshot.
- Hit = dominant signed displacement axis matches the request, with motion >0.1 mm.
- Random control matches the correct template's L2 norm; shuffled control rotates direction labels.
- Confidence intervals resample whole episodes; one episode is a smoke test only.

| Method | Alpha | Cases | Direction hit | Projected cm | Relative to direct | Action align cos | Action MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.25 | 300 | 0.0% | 0.000 | 0.000 | 0.000 | 8.929e-03 |
| baseline | 0.5 | 300 | 0.0% | 0.000 | 0.000 | 0.000 | 3.559e-02 |
| direct | 0.25 | 300 | 100.0% | 2.858 | 1.000 | 1.000 | 0.000e+00 |
| direct | 0.5 | 300 | 100.0% | 5.681 | 1.000 | 1.000 | 0.000e+00 |
| transfer | 0.25 | 300 | 100.0% | 1.986 | 0.699 | 0.990 | 1.243e-03 |
| transfer | 0.5 | 300 | 100.0% | 4.023 | 0.712 | 0.992 | 4.624e-03 |
| shuffled | 0.25 | 300 | 0.0% | -0.077 | -0.027 | 0.008 | 1.402e-02 |
| shuffled | 0.5 | 300 | 0.0% | -0.149 | -0.026 | 0.010 | 5.634e-02 |
| random | 0.25 | 300 | 15.3% | 0.008 | 0.003 | 0.015 | 9.129e-03 |
| random | 0.5 | 300 | 16.3% | -0.001 | -0.000 | 0.022 | 3.603e-02 |

## Per direction

Action align cos = cosine between the mean executed-step action change (vs. baseline) and the requested 7-D direction; 1 = the decoded actions move exactly that way.

| Arm | Direction | Group | Cases | Hit | Action align cos | Action proj |
|---|---|---|---:|---:|---:|---:|
| transfer | +x | translation | 100 | 100.0% | 0.991 | 0.285 |
| transfer | -x | translation | 100 | 100.0% | 0.990 | 0.312 |
| transfer | +y | translation | 100 | 100.0% | 0.986 | 0.266 |
| transfer | -y | translation | 100 | 100.0% | 0.990 | 0.260 |
| transfer | +z | translation | 100 | 100.0% | 0.993 | 0.226 |
| transfer | -z | translation | 100 | 100.0% | 0.996 | 0.250 |
| shuffled | +x | translation | 100 | 0.0% | -0.030 | -0.005 |
| shuffled | -x | translation | 100 | 0.0% | -0.008 | -0.001 |
| shuffled | +y | translation | 100 | 0.0% | -0.001 | 0.000 |
| shuffled | -y | translation | 100 | 0.0% | -0.010 | -0.002 |
| shuffled | +z | translation | 100 | 0.0% | 0.043 | 0.012 |
| shuffled | -z | translation | 100 | 0.0% | 0.059 | 0.024 |
| random | +x | translation | 100 | 25.0% | 0.099 | 0.002 |
| random | -x | translation | 100 | 21.0% | -0.075 | -0.003 |
| random | +y | translation | 100 | 11.0% | 0.017 | 0.001 |
| random | -y | translation | 100 | 13.0% | 0.070 | 0.002 |
| random | +z | translation | 100 | 7.0% | -0.039 | -0.001 |
| random | -z | translation | 100 | 18.0% | 0.040 | 0.001 |
| direct | +x | translation | 100 | 100.0% | 1.000 | 0.366 |
| direct | -x | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +y | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -y | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +z | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -z | translation | 100 | 100.0% | 1.000 | 0.375 |

## Interpretation

Transfer substantially outperforming the shuffled and random controls supports usable direction noise transfer within these test states. Relative projection near 1 approaches the direct-action reference. Task completion and transfer to other tasks are separate measurements.
Frozen means use only the source probe. No test displacement, reference action, or test noise is used to fit, scale, select, or update a template.
