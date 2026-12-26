# `direction_templates` projection: +x, -x, +y, -y, +z, -z

Probe: `runs/noise_action_map/direction_templates/elements_pi05/probe/probe.npz`  method: inv:flowdagger  cases: 600  readable target: alpha * v on (x/y/z)

## PCA

| View | PC1 | PC2 | PC3 | held-out nearest-centroid acc. | chance |
|---|---:|---:|---:|---:|---:|
| flat (H x 7) | 38.5% | 30.2% | 25.2% | 100.0% | 16.7% |
| mean (7-D mean over chunk) | 40.5% | 31.6% | 26.4% | 100.0% | 16.7% |

## 7-D -> 3-D

Scored on held-out episodes: R^2 of predicting alpha * v on the target axes, and the share of cases whose projected point is nearest (cosine) to the asked direction.

| Projection | R^2 x | R^2 y | R^2 z | direction acc. |
|---|---:|---:|---:|---:|
| PCA top-3 (unsupervised) | 0.937 | 0.966 | 0.962 | 100.0% |
| noise dims x/y/z directly (no fit) | 0.949 | 0.967 | 0.962 | 100.0% |
| linear readout 7 -> 3 (mean view) | 0.955 | 0.969 | 0.962 | 100.0% |
| linear readout H*7 -> 3 (flat view) | 0.971 | 0.978 | 0.965 | 100.0% |
