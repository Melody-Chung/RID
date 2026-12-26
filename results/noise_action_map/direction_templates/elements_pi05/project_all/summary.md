# `direction_templates` projection: +x, -x, +y, -y, +z, -z, +rx, -rx, +ry, -ry, +rz, -rz, +g, -g

Probe: `runs/noise_action_map/direction_templates/elements_pi05/probe/probe.npz`  method: inv:flowdagger  cases: 1400  readable target: alpha * v on (x/y/z)

## PCA

| View | PC1 | PC2 | PC3 | held-out nearest-centroid acc. | chance |
|---|---:|---:|---:|---:|---:|
| flat (H x 7) | 29.0% | 23.7% | 16.2% | 96.6% | 7.1% |
| mean (7-D mean over chunk) | 30.7% | 25.1% | 17.1% | 95.9% | 7.1% |

## 7-D -> 3-D

Scored on held-out episodes: R^2 of predicting alpha * v on the target axes, and the share of cases whose projected point is nearest (cosine) to the asked direction.

| Projection | R^2 x | R^2 y | R^2 z | direction acc. |
|---|---:|---:|---:|---:|
| PCA top-3 (unsupervised) | 0.108 | 0.058 | 0.009 | 54.7% |
| noise dims x/y/z directly (no fit) | 0.810 | 0.933 | 0.902 | 100.0% |
| linear readout 7 -> 3 (mean view) | 0.882 | 0.954 | 0.940 | 100.0% |
| linear readout H*7 -> 3 (flat view) | 0.922 | 0.969 | 0.950 | 100.0% |
