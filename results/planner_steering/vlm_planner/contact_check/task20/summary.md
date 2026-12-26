# `vlm_planner` stress: arm=direct task=20 radius=2.0 lam=0.5

| planner error (cm) | success | mean steps | grasp attempts | oracle decisions | command changes | first-grasp error median (cm) | container moved median (cm) | mean push strength |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1/2 | 290 | 2.00 | 7.5 | nan | 0.66 | 0.0 | nan |

First-grasp error = horizontal hand-to-object distance (true object) when closing on the first attempt; the injected planner error is the row's first column. Push strength: 1 = the planner's full offset, 0 = pi0 alone (soft arms only).
