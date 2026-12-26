# `direction_templates` projection: +x, -x, +y, -y, +z, -z, +rx, -rx, +ry, -ry, +rz, -rz, +g, -g

Probe: `runs/noise_action_map/direction_templates/elements/probe/probe.npz`  method: inv:flowdagger  cases: 1400  readable target: alpha * v on (x/y/z)

## PCA

| View | PC1 | PC2 | PC3 | held-out nearest-centroid acc. | chance |
|---|---:|---:|---:|---:|---:|
| flat (H x 7) | 24.8% | 21.9% | 10.1% | 96.1% | 7.1% |
| mean (7-D mean over chunk) | 29.2% | 25.7% | 11.7% | 96.6% | 7.1% |

## 7-D -> 3-D

Scored on held-out episodes: R^2 of predicting alpha * v on the target axes, and the share of cases whose projected point is nearest (cosine) to the asked direction.

| Projection | R^2 x | R^2 y | R^2 z | direction acc. |
|---|---:|---:|---:|---:|
| PCA top-3 (unsupervised) | 0.242 | 0.139 | 0.021 | 66.7% |
| noise dims x/y/z directly (no fit) | 0.936 | 0.935 | 0.959 | 100.0% |
| linear readout 7 -> 3 (mean view) | 0.965 | 0.956 | 0.968 | 100.0% |
| linear readout H*7 -> 3 (flat view) | 0.961 | 0.947 | 0.956 | 100.0% |
