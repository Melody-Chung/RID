# `vlm_planner` stress: arm=noise_select task=46 radius=2.0 lam=0.5

| planner error (cm) | success | mean steps | grasp attempts | oracle decisions | first-grasp error median (cm) | container moved median (cm) | mean push strength |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8/8 | 136 | 1.00 | 7.0 | 1.48 | 0.0 | 0.53 |
| 2 | 2/8 | 282 | 2.62 | 14.4 | 1.01 | 0.0 | 0.58 |
| 4 | 3/8 | 264 | 2.62 | 14.2 | 4.10 | 0.0 | 0.57 |

First-grasp error = horizontal hand-to-object distance (true object) when closing on the first attempt; the injected planner error is the row's first column. Push strength: 1 = the planner's full offset, 0 = pi0 alone (soft arms only).
