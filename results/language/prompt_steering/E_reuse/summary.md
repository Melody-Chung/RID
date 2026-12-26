# `prompt_steering` E: reuse the inverted noise z* for later chunks?

Target = Astra's own corrected chunk at the later chunk. retention 1 = full correction, 0 = pi0 alone. Cells: median retention / median err cm (chunks with correction > 0.5 cm), gripper ok.

## all

| lag k | pairs | base | reuse_z | reuse_z_eps | off_z0 | off_zc | act_reuse |
|---:|---:|---|---|---|---|---|---|
| 0 | 191 | 0.00 / 3.83 / 92% | 1.00 / 0.01 / 100% | 1.01 / 0.21 / 100% | 1.01 / 0.19 / 99% | 1.00 / 0.01 / 100% | 1.00 / 0.00 / 100% |
| 1 | 185 | 0.00 / 3.82 / 91% | 0.50 / 3.27 / 90% | 0.51 / 3.28 / 90% | 0.63 / 3.25 / 91% | 0.61 / 3.30 / 92% | 0.56 / 3.55 / 90% |
| 2 | 179 | 0.00 / 3.82 / 91% | -0.09 / 6.25 / 88% | -0.10 / 6.24 / 87% | -0.07 / 5.98 / 87% | -0.08 / 6.13 / 88% | 0.00 / 5.56 / 80% |
| 4 | 167 | 0.00 / 3.81 / 90% | -0.08 / 7.32 / 86% | -0.08 / 7.29 / 86% | -0.12 / 7.72 / 85% | -0.13 / 7.82 / 87% | 0.00 / 6.75 / 65% |

## same plan (Astra direction unchanged)

| lag k | pairs | base | reuse_z | reuse_z_eps | off_z0 | off_zc | act_reuse |
|---:|---:|---|---|---|---|---|---|
| 0 | 191 | 0.00 / 3.83 / 92% | 1.00 / 0.01 / 100% | 1.01 / 0.21 / 100% | 1.01 / 0.19 / 99% | 1.00 / 0.01 / 100% | 1.00 / 0.00 / 100% |
| 1 | 83 | 0.00 / 3.94 / 92% | 0.93 / 1.20 / 96% | 0.94 / 1.24 / 96% | 0.95 / 1.07 / 96% | 0.97 / 1.03 / 98% | 1.00 / 0.23 / 100% |
| 2 | 32 | 0.00 / 5.71 / 91% | 0.82 / 1.79 / 91% | 0.82 / 1.83 / 91% | 0.78 / 1.52 / 91% | 0.83 / 1.46 / 94% | 1.00 / 0.28 / 100% |
| 4 | 2 | 0.00 / 2.75 / 50% | 0.95 / 1.98 / 100% | 0.93 / 2.02 / 100% | 1.21 / 1.18 / 50% | 1.20 / 1.31 / 50% | 1.00 / 0.00 / 100% |

## plan changed

| lag k | pairs | base | reuse_z | reuse_z_eps | off_z0 | off_zc | act_reuse |
|---:|---:|---|---|---|---|---|---|
| 1 | 102 | 0.00 / 3.57 / 91% | -0.18 / 7.15 / 85% | -0.19 / 7.20 / 86% | -0.09 / 7.06 / 86% | -0.10 / 6.70 / 87% | 0.00 / 6.61 / 81% |
| 2 | 147 | 0.00 / 3.60 / 91% | -0.27 / 7.30 / 87% | -0.28 / 7.30 / 87% | -0.27 / 7.22 / 86% | -0.27 / 6.94 / 86% | 0.00 / 6.82 / 76% |
| 4 | 165 | 0.00 / 3.82 / 91% | -0.09 / 7.52 / 85% | -0.09 / 7.44 / 86% | -0.13 / 7.73 / 85% | -0.13 / 7.86 / 87% | 0.00 / 6.81 / 64% |

## Noise offset similarity and the uncertainty signal

dz_cos: cosine between the noise offsets dz_i and dz_j (1 = the same correction lives in the same noise direction). spread: sd (cm) of 4 decodes of z*_i + 0.3 eps at obs_j. corr: Spearman between spread and the reuse_z error.

| lag k | dz_cos same plan | dz_cos changed | spread median | corr(spread, err) |
|---:|---:|---:|---:|---:|
| 0 | 1.00 | nan | 0.10 | +0.08 |
| 1 | 0.73 | 0.03 | 0.10 | +0.28 |
| 2 | 0.69 | 0.00 | 0.11 | +0.29 |
| 4 | 0.57 | 0.00 | 0.11 | +0.45 |
