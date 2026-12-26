# `vlm_command`: Astra (gpt-6.3-astra, medium) commands only the gripper or only the speed: noise vs residual

Decision rule (DESIGN.md): noise ≥ residual if the paired 95 % bootstrap interval of (noise − residual) stays above −0.10; noise > residual if also McNemar p < 0.05.

## G: gripper only (grasp and lift from above the object, 64 steps)

| arm | all | 2 cm | 5 cm | 10 cm | 15 cm | task 46 | task 58 | Astra calls / start | first `close`: hand above object (cm, median) | closed on nothing | |z|²/n (dims 0–6) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| π0 alone | 32/64 = **0.50** [0.38, 0.62] | 0.50 | 0.56 | 0.50 | 0.44 | 0.97 | 0.03 | 0.0 | – (n=0) | 0.05 | 1.00 |
| close at once, noise | 42/64 = **0.66** [0.53, 0.76] | 0.50 | 0.81 | 0.69 | 0.62 | 0.97 | 0.34 | 0.0 | – (n=0) | 0.02 | 1.21 |
| close at once, residual | 34/64 = **0.53** [0.41, 0.65] | 0.81 | 1.00 | 0.31 | 0.00 | 0.50 | 0.56 | 0.0 | – (n=0) | 0.39 | 1.00 |
| Astra (positions) + noise | 41/64 = **0.64** [0.52, 0.75] | 0.50 | 0.81 | 0.69 | 0.56 | 0.97 | 0.31 | 4.8 | 5.0 (n=64) | 0.02 | 1.19 |
| Astra (positions) + residual | 44/64 = **0.69** [0.57, 0.79] | 0.69 | 0.81 | 0.69 | 0.56 | 0.97 | 0.41 | 4.6 | 3.2 (n=64) | 0.03 | 1.00 |
| Astra (images only) + noise | 42/64 = **0.66** [0.53, 0.76] | 0.50 | 0.81 | 0.69 | 0.62 | 0.97 | 0.34 | 4.7 | 7.7 (n=64) | 0.02 | 1.21 |
| Astra (images only) + residual | 45/64 = **0.70** [0.58, 0.80] | 0.56 | 0.81 | 0.81 | 0.62 | 0.97 | 0.44 | 4.6 | 1.9 (n=64) | 0.09 | 1.00 |

Success = at step 64 the object is ≥ 3 cm above its start and within 6 cm of the hand (`scripted_command`'s rule); [ ] = Wilson 95 % interval. |z|²/n for N(0, I) is 1 ± 0.076 (n = 350).

### Paired (same start)

| first | second | n | first | second | difference [95 % CI] | only first / only second | McNemar p | verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| Astra (positions) + noise (primary) | Astra (positions) + residual | 64 | 0.64 | 0.69 | -0.05 [-0.12, +0.03] | 2 / 5 | 0.453 | no clear difference |
| Astra (images only) + noise (primary) | Astra (images only) + residual | 64 | 0.66 | 0.70 | -0.05 [-0.11, +0.00] | 0 / 3 | 0.25 | no clear difference |
| close at once, noise | close at once, residual | 64 | 0.66 | 0.53 | +0.12 [-0.05, +0.30] | 19 / 11 | 0.2 | first ≥ second (non-inferior) |
| Astra (positions) + noise | π0 alone | 64 | 0.64 | 0.50 | +0.14 [+0.06, +0.23] | 9 / 0 | 0.00391 | first > second |
| Astra (images only) + noise | π0 alone | 64 | 0.66 | 0.50 | +0.16 [+0.08, +0.25] | 10 / 0 | 0.00195 | first > second |
| Astra (positions) + residual | π0 alone | 64 | 0.69 | 0.50 | +0.19 [+0.09, +0.28] | 12 / 0 | 0.000488 | first > second |
| Astra (images only) + residual | π0 alone | 64 | 0.70 | 0.50 | +0.20 [+0.11, +0.31] | 13 / 0 | 0.000244 | first > second |

Start height 2–5 cm:

| first | second | n | first | second | difference [95 % CI] | only first / only second | McNemar p | verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| Astra (positions) + noise (primary) | Astra (positions) + residual | 32 | 0.66 | 0.75 | -0.09 [-0.19, +0.00] | 0 / 3 | 0.25 | no clear difference |
| Astra (images only) + noise (primary) | Astra (images only) + residual | 32 | 0.66 | 0.69 | -0.03 [-0.09, +0.00] | 0 / 1 | 1 | first ≥ second (non-inferior) |
| close at once, noise | close at once, residual | 32 | 0.66 | 0.91 | -0.25 [-0.41, -0.12] | 0 / 8 | 0.00781 | second > first |

Start height 10–15 cm:

| first | second | n | first | second | difference [95 % CI] | only first / only second | McNemar p | verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| Astra (positions) + noise (primary) | Astra (positions) + residual | 32 | 0.62 | 0.62 | +0.00 [-0.12, +0.12] | 2 / 2 | 1 | no clear difference |
| Astra (images only) + noise (primary) | Astra (images only) + residual | 32 | 0.66 | 0.72 | -0.06 [-0.16, +0.00] | 0 / 2 | 0.5 | no clear difference |
| close at once, noise | close at once, residual | 32 | 0.66 | 0.16 | +0.50 [+0.25, +0.72] | 19 / 3 | 0.000855 | first > second |

Sanity: first chunk (before any push) equal across the arms of a start: max |Δa| = 0.00e+00. Astra: 1202 calls, median 5.2 s, median 1862.0 tokens; failed calls 0; setup failures excluded.

Part T (speed) was not run: DESIGN.md, amendment 2.
