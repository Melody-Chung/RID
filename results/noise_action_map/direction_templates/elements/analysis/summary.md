# `direction_templates`: element actions in noise space

Probe: `runs/noise_action_map/direction_templates/elements/probe/probe.npz`  task: open_the_middle_drawer_of_the_cabinet  states: 50  dims: act (act = the 7 action dims of the noise, all = 32)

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
| direct | -g | gripper | 100 | 0% | n/a | 98% |
| inv:flowdagger | +x | translation | 100 | 100% | 2.43e-05 | 0% |
| inv:flowdagger | -x | translation | 100 | 100% | 2.01e-05 | 0% |
| inv:flowdagger | +y | translation | 100 | 100% | 5.08e-05 | 0% |
| inv:flowdagger | -y | translation | 100 | 100% | 2.55e-05 | 0% |
| inv:flowdagger | +z | translation | 100 | 100% | 2.09e-05 | 0% |
| inv:flowdagger | -z | translation | 100 | 100% | 3.01e-05 | 0% |
| inv:flowdagger | +rx | rotation | 100 | 100% | 1.87e-05 | 0% |
| inv:flowdagger | -rx | rotation | 100 | 100% | 1.03e-05 | 0% |
| inv:flowdagger | +ry | rotation | 100 | 100% | 2.72e-05 | 0% |
| inv:flowdagger | -ry | rotation | 100 | 100% | 2.30e-05 | 0% |
| inv:flowdagger | +rz | rotation | 100 | 100% | 1.83e-05 | 0% |
| inv:flowdagger | -rz | rotation | 100 | 100% | 2.28e-05 | 0% |
| inv:flowdagger | +g | gripper | 100 | 100% | 2.42e-05 | 0% |
| inv:flowdagger | -g | gripper | 100 | 0% | 1.26e-05 | 98% |

No-op edits: the base chunk already had that gripper value, so dz is ~0 there.

## inv:flowdagger

- cases: 1400; PCA explained variance PC1-3: 24.8%, 21.9%, 10.1%
- cross-state cosine, same direction: **0.786**; different directions: -0.051
- leave-one-episode-out nearest-centroid accuracy: **96.1%** (chance 7.1%)

Mean dz per noise action dim (rows: edited direction; a clean diagonal means the edit of action dim d mostly changes noise dim d):

| direction | x | y | z | rx | ry | rz | grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| +x | +2.442 | -0.123 | -0.345 | -0.080 | +0.154 | +0.917 | +0.105 |
| -x | -2.498 | +0.150 | +0.545 | -0.296 | +0.181 | -0.623 | -0.080 |
| +y | -0.014 | +2.443 | +0.011 | +0.020 | +0.013 | +0.050 | +0.069 |
| -y | +0.200 | -2.988 | +0.228 | -0.351 | +0.146 | +0.506 | +0.058 |
| +z | -0.073 | -0.243 | +2.449 | -0.108 | -0.162 | +0.100 | -0.018 |
| -z | +0.124 | +0.196 | -2.267 | -0.143 | +0.223 | -0.044 | +0.044 |
| +rx | +0.006 | +0.015 | +0.168 | +3.705 | +0.058 | -0.144 | -0.059 |
| -rx | +0.009 | -0.262 | +0.235 | -4.816 | +0.273 | +0.210 | +0.127 |
| +ry | -0.068 | -0.191 | +0.039 | -0.291 | +2.841 | +0.287 | +0.028 |
| -ry | +0.065 | +0.140 | +0.063 | -0.067 | -2.677 | -0.299 | -0.048 |
| +rz | +0.550 | -0.440 | +0.239 | -0.346 | +0.634 | +4.317 | +0.296 |
| -rz | -0.375 | +0.285 | +0.152 | -0.285 | -0.008 | -3.552 | -0.041 |
| +g | +0.011 | -0.225 | -0.193 | -0.104 | -0.052 | +0.064 | +3.269 |
| -g | +0.003 | -0.004 | -0.003 | -0.001 | +0.002 | -0.002 | -0.001 |

