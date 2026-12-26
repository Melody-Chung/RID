# `direction_templates` (composites): composite actions vs element actions in noise space

Probe: `runs/noise_action_map/direction_templates/composites/probe/probe.npz`  states: 50  dims: act

cos(sum) = cos(dz_ab, dz_a + dz_b); control = cos(dz_ab, dz_a + dz_c) with c an unrelated element; w = least-squares weights in dz_ab ~ w_a dz_a + w_b dz_b. Additive noise: cos(sum) and R2 near 1, w near (1, 1), and cos(sum) clearly above control.

## Control: robot motion hit rate

| Editor | Composite | Hit |
|---|---|---:|
| direct | +x+z | 100% |
| direct | -x+z | 100% |
| direct | +x-z | 100% |
| direct | +x+y | 100% |
| direct | +y+z | 100% |
| direct | +z+g | 100% |
| inv:flowdagger | +x+z | 100% |
| inv:flowdagger | -x+z | 100% |
| inv:flowdagger | +x-z | 100% |
| inv:flowdagger | +x+y | 100% |
| inv:flowdagger | +y+z | 100% |
| inv:flowdagger | +z+g | 100% |

## inv:flowdagger

| Composite | n | cos(sum) | control | rel. err | |dz_ab|/|sum| | w | R2 | template cos(sum) | action cos(sum) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| +x+z | 50 | 0.919 | 0.402 | 0.461 | 0.86 | (0.83, 0.75) | 0.797 | 0.996 | 0.999 |
| -x+z | 50 | 0.949 | 0.486 | 0.363 | 0.88 | (0.87, 0.80) | 0.902 | 0.998 | 0.999 |
| +x-z | 50 | 0.930 | 0.530 | 0.440 | 0.85 | (0.85, 0.72) | 0.867 | 0.996 | 0.999 |
| +x+y | 50 | 0.927 | 0.449 | 0.467 | 0.83 | (0.76, 0.78) | 0.807 | 0.997 | 0.999 |
| +y+z | 50 | 0.929 | 0.490 | 0.418 | 0.89 | (0.88, 0.76) | 0.834 | 0.993 | 0.999 |
| +z+g | 50 | 0.972 | 0.306 | 0.239 | 0.99 | (0.88, 0.99) | 0.938 | 0.997 | 1.000 |

