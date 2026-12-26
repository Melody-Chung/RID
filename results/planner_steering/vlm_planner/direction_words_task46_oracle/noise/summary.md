# `vlm_planner` stress: arm=noise_q task=46 radius=2.0 lam=0.5

| planner error (deg) | success | mean steps | grasp attempts | oracle decisions | command changes | first-grasp error median (cm) | container moved median (cm) | mean push strength |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6/10 | 237 | 1.40 | 9.4 | 23.7 | 1.43 | 0.0 | nan |
| 20 | 8/10 | 222 | 1.10 | 7.7 | 23.7 | 1.74 | 0.0 | nan |
| 40 | 4/10 | 277 | 1.50 | 8.9 | 31.8 | 1.51 | 0.4 | nan |

First-grasp error = horizontal hand-to-object distance (true object) when closing on the first attempt; the injected planner error is the row's first column. Push strength: 1 = the planner's full offset, 0 = pi0 alone (soft arms only).
