# `vlm_planner` stress: arm=direct_soft task=46 radius=2.0 lam=0.5

| planner error (cm) | success | mean steps | grasp attempts | oracle decisions | first-grasp error median (cm) | container moved median (cm) | mean push strength |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8/8 | 158 | 1.25 | 8.2 | 1.22 | 0.0 | 0.46 |
| 2 | 3/8 | 249 | 2.12 | 12.1 | 0.91 | 0.0 | 0.58 |
| 4 | 1/8 | 276 | 2.75 | 15.1 | 3.73 | 0.0 | 0.65 |

First-grasp error = horizontal hand-to-object distance (true object) when closing on the first attempt; the injected planner error is the row's first column. Push strength: 1 = the planner's full offset, 0 = pi0 alone (soft arms only).
