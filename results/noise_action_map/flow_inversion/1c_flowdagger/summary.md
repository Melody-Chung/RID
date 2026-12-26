# Frozen direction noise transfer

- Source probe: `runs/noise_action_map/flow_inversion/1a_probe/probe.npz`
- Source SHA256: `c225eae61b2609bf6088d95fff14f1e26ff1d5d2695bd0606b9a12952f34d038`
- Frozen templates: `z_direction - z_none, matched by training state and method`; `arithmetic mean over training states, separately per direction and alpha`
- Task: `open_the_middle_drawer_of_the_cabinet`; same training/test task: True
- Test: 50 states, 13 episodes, 3000 cases
- Elapsed: 52.65 minutes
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
| transfer | 0.25 | 300 | 100.0% | 3.090 | 1.081 | 0.992 | 1.163e-03 |
| transfer | 0.5 | 300 | 100.0% | 6.232 | 1.096 | 0.993 | 4.929e-03 |
| shuffled | 0.25 | 300 | 0.0% | -0.185 | -0.063 | -0.014 | 2.046e-02 |
| shuffled | 0.5 | 300 | 0.0% | -0.343 | -0.059 | -0.011 | 8.257e-02 |
| random | 0.25 | 300 | 15.7% | 0.010 | 0.003 | 0.016 | 9.212e-03 |
| random | 0.5 | 300 | 16.0% | -0.002 | -0.000 | 0.023 | 3.626e-02 |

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
| shuffled | +x | translation | 100 | 0.0% | -0.021 | -0.007 |
| shuffled | -x | translation | 100 | 0.0% | -0.015 | -0.005 |
| shuffled | +y | translation | 100 | 0.0% | -0.013 | -0.004 |
| shuffled | -y | translation | 100 | 0.0% | -0.027 | -0.011 |
| shuffled | +z | translation | 100 | 0.0% | 0.010 | 0.004 |
| shuffled | -z | translation | 100 | 0.0% | -0.009 | 0.008 |
| random | +x | translation | 100 | 24.0% | 0.108 | 0.003 |
| random | -x | translation | 100 | 20.0% | -0.082 | -0.004 |
| random | +y | translation | 100 | 11.0% | 0.014 | 0.001 |
| random | -y | translation | 100 | 13.0% | 0.075 | 0.003 |
| random | +z | translation | 100 | 7.0% | -0.046 | -0.001 |
| random | -z | translation | 100 | 20.0% | 0.048 | 0.001 |
| direct | +x | translation | 100 | 100.0% | 1.000 | 0.366 |
| direct | -x | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +y | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -y | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | +z | translation | 100 | 100.0% | 1.000 | 0.375 |
| direct | -z | translation | 100 | 100.0% | 1.000 | 0.375 |

## Interpretation

Transfer substantially outperforming the shuffled and random controls supports usable direction noise transfer within these test states. Relative projection near 1 approaches the direct-action reference. Task completion and transfer to other tasks are separate measurements.
Frozen means use only the source probe. No test displacement, reference action, or test noise is used to fit, scale, select, or update a template.
