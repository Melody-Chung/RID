# `direction_templates` projection: +x, -x, +y, -y, +z, -z

Probe: `runs/noise_action_map/direction_templates/elements/probe/probe.npz`  method: inv:flowdagger  cases: 600  readable target: alpha * v on (x/y/z)

## PCA

| View | PC1 | PC2 | PC3 | held-out nearest-centroid acc. | chance |
|---|---:|---:|---:|---:|---:|
| flat (H x 7) | 33.1% | 31.5% | 19.1% | 100.0% | 16.7% |
| mean (7-D mean over chunk) | 39.7% | 37.2% | 22.2% | 100.0% | 16.7% |

## 7-D -> 3-D

Scored on held-out episodes: R^2 of predicting alpha * v on the target axes, and the share of cases whose projected point is nearest (cosine) to the asked direction.

| Projection | R^2 x | R^2 y | R^2 z | direction acc. |
|---|---:|---:|---:|---:|
| PCA top-3 (unsupervised) | 0.971 | 0.960 | 0.978 | 100.0% |
| noise dims x/y/z directly (no fit) | 0.971 | 0.961 | 0.979 | 100.0% |
| linear readout 7 -> 3 (mean view) | 0.973 | 0.966 | 0.980 | 100.0% |
| linear readout H*7 -> 3 (flat view) | 0.952 | 0.936 | 0.956 | 100.0% |
