# `vlm_planner` stress: arm=direct_q task=46 radius=2.0 lam=0.5

| planner error (deg) | success | mean steps | grasp attempts | oracle decisions | command changes | first-grasp error median (cm) | container moved median (cm) | mean push strength |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7/10 | 252 | 1.20 | 8.3 | 25.4 | 1.65 | 0.0 | nan |
| 20 | 7/10 | 240 | 1.30 | 7.9 | 25.4 | 1.74 | 0.0 | nan |
| 40 | 4/10 | 287 | 1.60 | 9.2 | 31.2 | 3.03 | 0.0 | nan |

First-grasp error = horizontal hand-to-object distance (true object) when closing on the first attempt; the injected planner error is the row's first column. Push strength: 1 = the planner's full offset, 0 = pi0 alone (soft arms only).
