# `direction_templates` (composites) in 3-D: composite noise vs sum of element noises

Probe: `runs/noise_action_map/direction_templates/composites/probe/probe.npz`  method: inv:flowdagger  cases: 600

dz averaged over chunk rows (7-D). 'kept' = share of the composite's 7-D squared norm that the 3-D view shows; low kept means the composite lives mostly outside those 3 axes (e.g. the gripper part of +z+g). single_pca explains 35.8%, 30.2%, 22.3% of the single-direction variance.

| Composite | cos 7-D (means) | cos 7-D (per state) | |ab|/|a+b| 7-D | axes: cos | axes: kept | single-PCA: cos | single-PCA: kept |
|---|---:|---:|---:|---:|---:|---:|---:|
| +x+z | 0.998 | 0.998 | 0.92 | 0.998 | 90% | 0.999 | 96% |
| -x+z | 1.000 | 0.999 | 0.93 | 1.000 | 96% | 1.000 | 99% |
| +x-z | 0.998 | 0.998 | 0.89 | 0.998 | 93% | 0.998 | 99% |
| +x+y | 0.999 | 0.999 | 0.87 | 1.000 | 95% | 0.999 | 46% |
| +y+z | 0.996 | 0.995 | 0.96 | 0.997 | 99% | 0.995 | 24% |
| +z+g | 1.000 | 0.999 | 1.04 | 0.999 | 22% | 1.000 | 91% |

3-D coordinates (noise x, y, z) of the composite mean vs the element sum:

| Composite | measured dz_ab | dz_a + dz_b |
|---|---|---|
| +x+z | (+1.69, -0.24, +1.38) | (+1.75, -0.29, +1.59) |
| -x+z | (-1.94, -0.05, +2.04) | (-2.08, -0.04, +2.23) |
| +x-z | (+1.78, +0.03, -1.72) | (+1.89, +0.09, -2.05) |
| +x+y | (+1.58, +1.74, -0.26) | (+1.79, +2.00, -0.36) |
| +y+z | (-0.08, +1.93, +1.58) | (-0.06, +1.89, +1.79) |
| +z+g | (-0.09, -0.37, +1.75) | (-0.04, -0.42, +1.68) |
