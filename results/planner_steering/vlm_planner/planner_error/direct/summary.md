# `vlm_planner` stress: arm=direct task=46 radius=2.0 lam=0.5

| planner error (cm) | success | mean steps | grasp attempts | oracle decisions | first-grasp error median (cm) | container moved median (cm) | mean push strength |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8/8 | 146 | 1.12 | 7.6 | 0.61 | 0.0 | nan |
| 2 | 3/8 | 283 | 2.50 | 14.0 | 1.59 | 0.0 | nan |
| 4 | 0/8 | 281 | 3.00 | 15.4 | 5.03 | 0.0 | nan |

First-grasp error = horizontal hand-to-object distance (true object) when closing on the first attempt; the injected planner error is the row's first column. Push strength: 1 = the planner's full offset, 0 = pi0 alone (soft arms only).
