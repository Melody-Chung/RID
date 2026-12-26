# `direction_templates` projection: +rx, -rx, +ry, -ry, +rz, -rz

Probe: `runs/noise_action_map/direction_templates/elements/probe/probe.npz`  method: inv:flowdagger  cases: 600  readable target: alpha * v on (rx/ry/rz)

## PCA

| View | PC1 | PC2 | PC3 | held-out nearest-centroid acc. | chance |
|---|---:|---:|---:|---:|---:|
| flat (H x 7) | 40.4% | 34.1% | 16.3% | 100.0% | 16.7% |
| mean (7-D mean over chunk) | 44.5% | 37.6% | 17.6% | 100.0% | 16.7% |

## 7-D -> 3-D

Scored on held-out episodes: R^2 of predicting alpha * v on the target axes, and the share of cases whose projected point is nearest (cosine) to the asked direction.

| Projection | R^2 rx | R^2 ry | R^2 rz | direction acc. |
|---|---:|---:|---:|---:|
| PCA top-3 (unsupervised) | 0.968 | 0.977 | 0.965 | 100.0% |
| noise dims rx/ry/rz directly (no fit) | 0.968 | 0.977 | 0.967 | 100.0% |
| linear readout 7 -> 3 (mean view) | 0.981 | 0.981 | 0.974 | 100.0% |
| linear readout H*7 -> 3 (flat view) | 0.958 | 0.974 | 0.963 | 100.0% |
