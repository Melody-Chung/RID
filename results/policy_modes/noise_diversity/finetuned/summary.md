# `noise_diversity`: noise diversity of pi0-LIBERO vs pi0-DROID vs pi0.5-DROID (open loop, same metrics)

K = 32 noises per state, first 8 steps; hand displacement in cm (DROID via Panda FK from joint velocities, FK error 0.000 cm; LIBERO via the `vlm_planner` mapper).

| metric | pi0-LIBERO | pi0-DROID | pi0.5-DROID |
|---|---:|---:|---:|
| states | 517 | 184 | 184 |
| median |mean motion| cm | 4.64 | 3.19 | 2.93 |
| median PC1 sd cm | 0.55 | 0.52 | 0.73 |
| p90 PC1 sd cm | 1.05 | 1.27 | 1.88 |
| median PC1 sd / motion | 0.13 | 0.15 | 0.23 |
| states with gripper split >= 20 % | 5% | 4% | 9% |
| real choice (`primitives` def.) | 11% | 15% | 28% |
|   of which motion modes (not gripper) | 5% | 11% | 19% |
| bimodal along PC1 beyond Gaussian p99 (scale-free) or gripper split | 8% | 10% | 16% |
| choice states scored for separability | 55 | 28 | 51 |
| noise -> mode accuracy (median) | 69% | 66% | 66% |
| majority guess (median) | 66% | 66% | 62% |
| Jacobian states | 517 | 60 | 60 |
| Jacobian same-dim share | 0.86 | 0.69 | 0.61 |
| Jacobian within +-2 steps | 0.89 | 0.84 | 0.73 |
| Jacobian >= 5 steps later | 0.02 | 0.03 | 0.04 |
| Jacobian gain |J| | 0.76 | 1.53 | 0.92 |
| Jacobian non-linearity | 0.28 | 0.17 | 0.27 |
| Jacobian effective rank | 14.8 | 15.3 | 10.1 |

Sanity (DROID): pi0-DROID: deterministic decode max diff 0, cos(first action, logged joint velocity) +0.98, cos(mean 8-step displacement, logged) +0.94 (n=154); pi0.5-DROID: deterministic decode max diff 0, cos(first action, logged joint velocity) +0.96, cos(mean 8-step displacement, logged) +0.92 (n=154)

Jacobian: LIBERO dims = end-effector x y z rx ry rz gripper (7); DROID dims = 7 joint velocities + gripper (8). Rows 0-9 in and out for all.
