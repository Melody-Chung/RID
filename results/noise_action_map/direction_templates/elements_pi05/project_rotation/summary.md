# `direction_templates` projection: +rx, -rx, +ry, -ry, +rz, -rz

Probe: `runs/noise_action_map/direction_templates/elements_pi05/probe/probe.npz`  method: inv:flowdagger  cases: 600  readable target: alpha * v on (rx/ry/rz)

## PCA

| View | PC1 | PC2 | PC3 | held-out nearest-centroid acc. | chance |
|---|---:|---:|---:|---:|---:|
| flat (H x 7) | 41.9% | 28.7% | 23.5% | 100.0% | 16.7% |
| mean (7-D mean over chunk) | 44.1% | 30.3% | 24.6% | 100.0% | 16.7% |

## 7-D -> 3-D

Scored on held-out episodes: R^2 of predicting alpha * v on the target axes, and the share of cases whose projected point is nearest (cosine) to the asked direction.

| Projection | R^2 rx | R^2 ry | R^2 rz | direction acc. |
|---|---:|---:|---:|---:|
| PCA top-3 (unsupervised) | 0.957 | 0.968 | 0.934 | 100.0% |
| noise dims rx/ry/rz directly (no fit) | 0.957 | 0.968 | 0.938 | 100.0% |
| linear readout 7 -> 3 (mean view) | 0.963 | 0.968 | 0.943 | 100.0% |
| linear readout H*7 -> 3 (flat view) | 0.961 | 0.942 | 0.941 | 100.0% |
