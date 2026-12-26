# `vlm_planner` stress: arm=noise task=46 radius=2.0 lam=0.5

| planner error (cm) | success | mean steps | grasp attempts | oracle decisions | first-grasp error median (cm) | container moved median (cm) | mean push strength |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8/8 | 145 | 1.12 | 7.6 | 0.33 | 0.0 | nan |
| 2 | 4/8 | 253 | 2.00 | 11.4 | 1.28 | 0.0 | nan |
| 4 | 1/8 | 278 | 2.88 | 14.8 | 4.15 | 0.0 | nan |

First-grasp error = horizontal hand-to-object distance (true object) when closing on the first attempt; the injected planner error is the row's first column. Push strength: 1 = the planner's full offset, 0 = pi0 alone (soft arms only).
