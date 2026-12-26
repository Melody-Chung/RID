# `direction_templates`: element actions in noise space

Probe: `runs/noise_action_map/direction_templates/elements_pi05/probe/probe.npz`  task: open_the_middle_drawer_of_the_cabinet  states: 50  dims: act (act = the 7 action dims of the noise, all = 32)

dz = z_direction - z_none, matched by state and inversion method.

## 0. Control: did the edit move the robot as asked?

| Editor | Direction | Group | n | Hit | Action MSE vs prompt | No-op edits |
|---|---|---|---:|---:|---:|---:|
| direct | +x | translation | 100 | 100% | n/a | 0% |
| direct | -x | translation | 100 | 100% | n/a | 0% |
| direct | +y | translation | 100 | 100% | n/a | 0% |
| direct | -y | translation | 100 | 100% | n/a | 0% |
| direct | +z | translation | 100 | 100% | n/a | 0% |
| direct | -z | translation | 100 | 100% | n/a | 0% |
| direct | +rx | rotation | 100 | 100% | n/a | 0% |
| direct | -rx | rotation | 100 | 100% | n/a | 0% |
| direct | +ry | rotation | 100 | 100% | n/a | 0% |
| direct | -ry | rotation | 100 | 100% | n/a | 0% |
| direct | +rz | rotation | 100 | 100% | n/a | 0% |
| direct | -rz | rotation | 100 | 100% | n/a | 0% |
| direct | +g | gripper | 100 | 100% | n/a | 0% |
| direct | -g | gripper | 100 | 0% | n/a | 100% |
| inv:flowdagger | +x | translation | 100 | 100% | 2.96e-05 | 0% |
| inv:flowdagger | -x | translation | 100 | 100% | 1.94e-05 | 0% |
| inv:flowdagger | +y | translation | 100 | 100% | 2.77e-05 | 0% |
| inv:flowdagger | -y | translation | 100 | 100% | 2.93e-05 | 0% |
| inv:flowdagger | +z | translation | 100 | 100% | 2.37e-05 | 0% |
| inv:flowdagger | -z | translation | 100 | 100% | 2.76e-05 | 0% |
| inv:flowdagger | +rx | rotation | 100 | 100% | 3.16e-06 | 0% |
| inv:flowdagger | -rx | rotation | 100 | 100% | 3.48e-06 | 0% |
| inv:flowdagger | +ry | rotation | 100 | 100% | 5.45e-06 | 0% |
| inv:flowdagger | -ry | rotation | 100 | 100% | 5.05e-06 | 0% |
| inv:flowdagger | +rz | rotation | 100 | 100% | 1.09e-05 | 0% |
| inv:flowdagger | -rz | rotation | 100 | 100% | 7.31e-06 | 0% |
| inv:flowdagger | +g | gripper | 100 | 100% | 2.63e-05 | 0% |
| inv:flowdagger | -g | gripper | 100 | 0% | 6.41e-06 | 100% |

No-op edits: the base chunk already had that gripper value, so dz is ~0 there.

## inv:flowdagger

- cases: 1400; PCA explained variance PC1-3: 29.0%, 23.7%, 16.2%
- cross-state cosine, same direction: **0.856**; different directions: -0.041
- leave-one-episode-out nearest-centroid accuracy: **96.6%** (chance 7.1%)

Mean dz per noise action dim (rows: edited direction; a clean diagonal means the edit of action dim d mostly changes noise dim d):

| direction | x | y | z | rx | ry | rz | grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| +x | +6.354 | -0.327 | -0.077 | -0.554 | +0.403 | +2.523 | +0.081 |
| -x | -4.323 | -0.067 | +0.705 | -0.043 | +0.199 | -0.774 | -0.084 |
| +y | +0.640 | +6.536 | +0.130 | -0.247 | +0.081 | +0.743 | -0.109 |
| -y | +0.872 | -7.106 | +0.076 | -1.407 | +0.654 | +1.673 | +0.014 |
| +z | +0.193 | -0.108 | +6.325 | -0.329 | +0.016 | +0.692 | -0.236 |
| -z | +0.462 | +0.013 | -5.745 | -0.210 | +0.288 | +0.178 | -0.086 |
| +rx | +0.673 | +0.364 | +0.511 | +8.165 | +0.880 | +2.321 | -0.743 |
| -rx | +0.771 | -1.271 | +0.028 | -13.518 | +0.477 | +0.260 | -0.417 |
| +ry | +0.265 | -0.275 | +0.100 | -1.283 | +9.098 | +1.489 | -0.152 |
| -ry | +1.159 | +0.222 | +0.555 | -0.806 | -7.267 | +0.956 | -0.316 |
| +rz | +3.213 | -0.990 | +1.373 | -1.116 | +1.130 | +12.010 | -0.596 |
| -rz | -0.254 | +0.528 | +0.352 | -1.630 | +0.783 | -6.134 | +0.097 |
| +g | +0.564 | -0.383 | -1.229 | -0.223 | -0.045 | +0.512 | +3.628 |
| -g | -0.003 | +0.006 | +0.003 | +0.002 | -0.002 | -0.000 | -0.015 |

