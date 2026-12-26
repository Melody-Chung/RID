# `direction_templates`, single state: inverted direction noise vs the Gaussian prior

- Model: **pi0-LIBERO** (OpenPI `pi0_libero`, frozen; flow matching, H=50, 10 Euler steps), robot Franka Panda (OSC delta control)
- Task: `libero_goal` 0, `open_the_middle_drawer_of_the_cabinet` ("open the middle drawer of the cabinet"); episode seed 0 (LIBERO init state 0 mod 50)
- Inversion: inv:flowdagger (action → noise), offset edits a_d += alpha on every chunk row; alphas 0.02, 0.05, 0.1, 0.25, 0.5; each branch executes K=10 steps from the same snapshot
- Gaussian samples: 200 draws of z ~ N(0, I) per state, decoded by pi0 and executed for K steps
- Same states and noise as `elements/probe` (states 000 and 003 at t=0 and t=30): z_base agrees with the `direction_templates` probe to max |Δz_base| = 0 over 2 states.

## State t=0

![](02_pca2d_t000.png)

### Noise space

Each edit's distance from z_none along its own direction, in units of the prior's std on that direction (N(0, I) has std 1 along any unit vector of the flat view, 1/√H in the mean view).

| Direction | hit (alphas) | σ at 0.02 | σ at 0.05 | σ at 0.1 | σ at 0.25 | σ at 0.5 | alpha at 1σ | alpha at 2σ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| +x | 5/5 | 6.9 | 7.1 | 9.2 | 14.8 | 26.9 | < 0.02 | < 0.02 |
| -x | 5/5 | 7.0 | 6.6 | 9.3 | 15.7 | 21.0 | < 0.02 | < 0.02 |
| +y | 5/5 | 6.9 | 8.1 | 10.2 | 14.4 | 19.7 | < 0.02 | < 0.02 |
| -y | 5/5 | 7.4 | 7.8 | 10.1 | 15.8 | 25.9 | < 0.02 | < 0.02 |
| +z | 5/5 | 6.7 | 6.9 | 9.0 | 15.3 | 22.4 | < 0.02 | < 0.02 |
| -z | 5/5 | 6.5 | 6.4 | 8.9 | 15.0 | 21.7 | < 0.02 | < 0.02 |
| +rx | 5/5 | 7.1 | 9.1 | 13.0 | 20.8 | 29.3 | < 0.02 | < 0.02 |
| -rx | 5/5 | 6.7 | 10.1 | 14.5 | 25.8 | 39.6 | < 0.02 | < 0.02 |
| +ry | 5/5 | 6.2 | 7.7 | 8.3 | 15.2 | 25.3 | < 0.02 | < 0.02 |
| -ry | 5/5 | 6.3 | 7.5 | 9.3 | 15.3 | 24.9 | < 0.02 | < 0.02 |
| +rz | 5/5 | 7.4 | 8.9 | 12.6 | 24.0 | 39.4 | < 0.02 | < 0.02 |
| -rz | 5/5 | 6.7 | 8.7 | 13.2 | 21.0 | 27.4 | < 0.02 | < 0.02 |

- **Inversion floor:** at the smallest alpha (0.02) the edits already sit 6.8σ (median) from z_none, and σ barely grows until alpha ≈ 0.05-0.1. Inverting a near-zero edit does not return a noise near z_none (the inversion is not unique, `flow_inversion` 1b), so no alpha in this range lands inside the 1σ or 2σ boundary.
- PCA explained variance (flat): 28.1%, 24.3%, 11.4%; (mean view): 32.5%, 27.5%, 12.6%.
- A Gaussian sample puts only 0.81% of its (flat) energy in the PC1–PC2 plane, so its spread there is the 1σ circle, while the alpha=0.5 edits sit 26σ out (median).
- |cos| between a sample's offset (z_i − z_base) and any direction's dz (alpha 0.25): median 0.034, max over samples×directions 0.183 (random vectors in 350 dims: ~0.053).

### What a Gaussian sample makes the robot do

![](04_behaviour_t000.png)

Label = closest of the 12 measured edit motions (cosine; translation and rotation scaled to the edits' typical size). Equivalent alpha = the sample's motion projected on that edit's motion, in alpha units. Reference = pi0's own branch from z_base. `~none` = motion < 10% of a typical edit.

| Label | share | mean cos | equivalent alpha (median, 90th pct) | agrees with action-only label | agrees with nearest noise direction |
|---|---:|---:|---|---:|---:|
| -x | 38% | 0.82 | 0.094, 0.145 | 91% | 0% |
| -ry | 16% | 0.74 | 0.050, 0.073 | 50% | 6% |
| +x | 14% | 0.81 | 0.096, 0.143 | 96% | 37% |
| +z | 8% | 0.69 | 0.050, 0.072 | 47% | 7% |
| -y | 7% | 0.70 | 0.050, 0.112 | 57% | 14% |
| +y | 6% | 0.66 | 0.042, 0.068 | 82% | 0% |
| +rz | 3% | 0.62 | 0.034, 0.076 | 17% | 0% |
| -rz | 3% | 0.72 | 0.042, 0.057 | 33% | 0% |
| -z | 2% | 0.71 | 0.047, 0.059 | 100% | 20% |
| +ry | 2% | 0.79 | 0.033, 0.059 | 100% | 60% |
| -rx | 2% | 0.63 | 0.030, 0.035 | 100% | 25% |

- Sample motion vs pi0's own branch after 10 steps: translation median 0.83 cm (90th pct 1.53), rotation median 2.49° (90th pct 3.92). An alpha=0.25 edit moves 3.01 cm / 14.85°.
- Gripper: 0% of samples change the gripper width by > 1 mm.
- Relative to the samples' mean motion instead of z_base: top labels -x 28%, +x 26%, -y 8%, -ry 8%.

## State t=30

![](02_pca2d_t030.png)

### Noise space

Each edit's distance from z_none along its own direction, in units of the prior's std on that direction (N(0, I) has std 1 along any unit vector of the flat view, 1/√H in the mean view).

| Direction | hit (alphas) | σ at 0.02 | σ at 0.05 | σ at 0.1 | σ at 0.25 | σ at 0.5 | alpha at 1σ | alpha at 2σ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| +x | 5/5 | 6.7 | 7.8 | 10.3 | 19.1 | 30.1 | < 0.02 | < 0.02 |
| -x | 5/5 | 5.5 | 8.3 | 11.2 | 19.0 | 26.7 | < 0.02 | < 0.02 |
| +y | 5/5 | 6.7 | 9.3 | 11.5 | 19.3 | 26.8 | < 0.02 | < 0.02 |
| -y | 5/5 | 6.7 | 7.9 | 10.6 | 19.2 | 31.0 | < 0.02 | < 0.02 |
| +z | 5/5 | 5.4 | 6.9 | 8.5 | 16.3 | 25.3 | < 0.02 | < 0.02 |
| -z | 5/5 | 5.5 | 6.4 | 8.7 | 15.5 | 24.5 | < 0.02 | < 0.02 |
| +rx | 5/5 | 6.7 | 9.8 | 15.1 | 26.0 | 38.1 | < 0.02 | < 0.02 |
| -rx | 5/5 | 6.6 | 10.0 | 15.3 | 31.1 | 50.6 | < 0.02 | < 0.02 |
| +ry | 5/5 | 5.4 | 7.1 | 9.1 | 17.3 | 30.6 | < 0.02 | < 0.02 |
| -ry | 5/5 | 6.5 | 6.9 | 9.0 | 16.8 | 27.9 | < 0.02 | < 0.02 |
| +rz | 5/5 | 7.3 | 8.6 | 13.2 | 26.4 | 42.3 | < 0.02 | < 0.02 |
| -rz | 5/5 | 6.6 | 8.7 | 14.2 | 27.4 | 37.5 | < 0.02 | < 0.02 |

- **Inversion floor:** at the smallest alpha (0.02) the edits already sit 6.6σ (median) from z_none, and σ barely grows until alpha ≈ 0.05-0.1. Inverting a near-zero edit does not return a noise near z_none (the inversion is not unique, `flow_inversion` 1b), so no alpha in this range lands inside the 1σ or 2σ boundary.
- PCA explained variance (flat): 30.0%, 24.4%, 12.1%; (mean view): 32.3%, 26.4%, 13.0%.
- A Gaussian sample puts only 1.03% of its (flat) energy in the PC1–PC2 plane, so its spread there is the 1σ circle, while the alpha=0.5 edits sit 30σ out (median).
- |cos| between a sample's offset (z_i − z_base) and any direction's dz (alpha 0.25): median 0.035, max over samples×directions 0.160 (random vectors in 350 dims: ~0.053).

### What a Gaussian sample makes the robot do

![](04_behaviour_t030.png)

Label = closest of the 12 measured edit motions (cosine; translation and rotation scaled to the edits' typical size). Equivalent alpha = the sample's motion projected on that edit's motion, in alpha units. Reference = pi0's own branch from z_base. `~none` = motion < 10% of a typical edit.

| Label | share | mean cos | equivalent alpha (median, 90th pct) | agrees with action-only label | agrees with nearest noise direction |
|---|---:|---:|---|---:|---:|
| +ry | 48% | 0.81 | 0.056, 0.085 | 76% | 6% |
| -z | 24% | 0.82 | 0.055, 0.089 | 84% | 18% |
| -rx | 6% | 0.69 | 0.027, 0.040 | 33% | 92% |
| -y | 5% | 0.69 | 0.037, 0.046 | 40% | 0% |
| +x | 4% | 0.67 | 0.047, 0.060 | 62% | 12% |
| +z | 4% | 0.76 | 0.041, 0.053 | 50% | 0% |
| ~none | 2% | 0.71 | 0.014, 0.018 | 0% | 0% |
| -x | 2% | 0.72 | 0.041, 0.058 | 100% | 0% |
| -ry | 2% | 0.81 | 0.035, 0.044 | 100% | 50% |
| -rz | 2% | 0.69 | 0.039, 0.042 | 100% | 33% |

- Sample motion vs pi0's own branch after 10 steps: translation median 0.59 cm (90th pct 0.99), rotation median 2.17° (90th pct 4.08). An alpha=0.25 edit moves 2.91 cm / 13.69°.
- Gripper: 0% of samples change the gripper width by > 1 mm.
- Relative to the samples' mean motion instead of z_base: top labels -z 19%, +z 18%, +ry 18%, -ry 14%.

## Figures and GIFs

- `02_pca2d_t*.png`: PCA of dz (flat and mean views), full and zoomed on the prior; `03_pca3d_t*.png`: 3-D; `04_behaviour_t*.png`: executed hand motion; `05_labels.png`: label shares.
- GIFs (in the run folder, one level up): `t*_inv_<dir>_a<alpha>.gif` = pi0's own branch | inverted edit, whole chunk executed; `t*_overview_translation.gif` / `_rotation.gif` = pi0 | six edits; `t*_gauss_<label>_s<i>.gif` = pi0 | the clearest Gaussian sample with that label; `t*_gauss_random.gif` = pi0 | five arbitrary samples.
