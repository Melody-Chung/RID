# `droid_inversion`: flow reversal on pi0.5-DROID and pi0-DROID

Open loop on the 184 `noise_diversity` DROID frames; FlowDAgger inversion; |z|²/n over the action block (rows 0..H−1, dims 0–7). pi0-LIBERO references: own chunk inverted ≈ 0.62, Astra's corrections 2.9–4.3 (`prompt_steering` B), action error 1.18 % (`flow_inversion` 1a).

## Checks

| model | states | OpenPI sampler | env round trip | determinism | first action vs logged (cos) |
|---|---:|---:|---:|---:|---:|
| pi0.5-DROID | 184 | 0.0205 | 7.5e-08 | 0.0 | 0.96 |
| pi0-DROID | 184 | 0.0032 | 6.0e-08 | 0.0 | 0.98 |

## 1. Accuracy and typicality

| | pi0.5-DROID | pi0-DROID |
|---|---:|---:|
| round-trip action error, own samples (median / p95) | 0.81 % / 1.95 % | 0.49 % / 1.34 % |
| round-trip action error, logged demo (median / p95) | 1.36 % / 3.06 % | 0.97 % / 2.40 % |
| cos(inverted, original noise), own samples | -0.78 | 0.06 |
| prior band (1 ± √(2/n)) | 0.87–1.13 | 0.84–1.16 |
| sampled noise | 0.99 | 0.99 |
| own samples, inverted (median / p95) | 0.27 / 0.45 | 0.54 / 0.87 |
| logged demo, inverted (median / p90) | **0.65** / 1.04 | **1.07** / 1.52 |
| demo / own (same state, median) | 2.33 | 1.97 |
| demos within the own-sample p95 / below the prior's upper edge | 0.17 / 0.95 | 0.23 / 0.62 |
| all 32 dims: own / demo | 1.42 / 1.46 | 1.10 / 1.27 |
| demo distance to the nearest sample / median sample distance | 0.56 | 0.58 |
| states with a real choice (`noise_diversity` definition, K=32) | 29 % (36 motion, 17 gripper) | 13 % (17 motion, 7 gripper) |

## 2. Mode selection at choice states

Medoid of each mode inverted (z_A, z_B) and decoded again at t and at the logged frame 8 steps later; compared with the noises that originally produced the two medoids and with 8 random noises there.

| | pi0.5-DROID | pi0-DROID |
|---|---:|---:|
| choice states with a next frame | 53 | 24 |
| mode gap at t (cm) | 2.59 | 2.46 |
| round trip: shift of the mode's displacement (cm) | 0.023 | 0.006 |
| |z_inv|²/n of the medoids | 0.28 | 0.56 |
| cos(z_inv, original noise) | -0.77 | 0.01 |
| t+8: gap between z_A and z_B, inverted (cm) | 1.08 | 0.80 |
| t+8: gap between the original noises (cm) | 1.21 | 0.84 |
| t+8: median gap between two random noises (cm) | 1.11 | 0.93 |
| t+8: inverted gap / random gap | 1.03 | 1.11 |
| t+8: original gap / random gap | 1.15 | 1.22 |
| t+8: inverted gap beyond the random 90th pct | 0.13 | 0.08 |
| t+8: original gap beyond the random 90th pct | 0.17 | 0.12 |
| cos(A−B at t+8, A−B at t), inverted / same sign | 0.86 / 0.89 | 0.90 / 0.92 |
| cos(A−B at t+8, A−B at t), original / same sign | 0.88 / 0.89 | 0.90 / 0.88 |

## 3. Inverted edits (diagonality in joint space)

One-dim push: +0.3 internal units on every row. Cartesian push: 2 cm over 8 steps through the pseudo-inverse of the Panda position Jacobian. same dim = share of the noise edit (action block) on the pushed dim (1/8 = no preference); cos = cosine between the noise edit and the action edit (1 = same shape); pad = share of the noise edit in the 24 padding dims; typ = |z|²/n of the edited noise (base: pi0.5-DROID 0.24, pi0-DROID 0.52).

| edit | pi0.5-DROID same dim | cos | pad | typ | round trip | pi0-DROID same dim | cos | pad | typ | round trip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| joint1 | 0.82 | 0.87 | 0.03 | 0.96 | 4.0 % | 0.72 | 0.79 | 0.10 | 1.15 | 4.9 % |
| joint2 | 0.72 | 0.82 | 0.03 | 1.14 | 3.9 % | 0.75 | 0.80 | 0.14 | 1.16 | 4.6 % |
| joint3 | 0.81 | 0.87 | 0.03 | 0.91 | 3.8 % | 0.75 | 0.79 | 0.11 | 1.11 | 4.9 % |
| joint4 | 0.69 | 0.81 | 0.03 | 1.31 | 3.6 % | 0.70 | 0.79 | 0.12 | 1.08 | 4.6 % |
| joint5 | 0.74 | 0.81 | 0.04 | 0.74 | 3.7 % | 0.69 | 0.74 | 0.15 | 0.96 | 4.9 % |
| joint6 | 0.62 | 0.76 | 0.03 | 0.66 | 3.4 % | 0.71 | 0.78 | 0.28 | 0.77 | 4.0 % |
| joint7 | 0.75 | 0.82 | 0.04 | 0.67 | 3.6 % | 0.67 | 0.74 | 0.18 | 0.98 | 4.6 % |
| gripper | 0.95 | 0.82 | 0.13 | 0.50 | 7.9 % | 0.98 | 0.88 | 0.19 | 1.24 | 7.6 % |
| +x | — | 0.77 | 0.03 | 0.70 | 4.1 % | — | 0.79 | 0.11 | 1.40 | 1.9 % |
| -x | — | 0.77 | 0.03 | 0.72 | 4.1 % | — | 0.77 | 0.10 | 1.33 | 2.0 % |
| +y | — | 0.88 | 0.03 | 0.62 | 7.0 % | — | 0.84 | 0.10 | 1.17 | 3.3 % |
| -y | — | 0.87 | 0.03 | 0.66 | 7.2 % | — | 0.84 | 0.11 | 1.21 | 3.4 % |
| +z | — | 0.79 | 0.03 | 0.61 | 8.1 % | — | 0.77 | 0.13 | 1.21 | 4.0 % |
| -z | — | 0.81 | 0.03 | 0.64 | 7.9 % | — | 0.79 | 0.13 | 1.18 | 3.4 % |

Figures: `fig_typicality.png`, `fig_edits.png`.
