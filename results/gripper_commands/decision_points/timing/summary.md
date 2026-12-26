# `decision_points` follow-up: does a gripper noise push move the switch in time?

pi0-LIBERO, 28 gripper decision points (`decision_points` / `jacobian` states), all 32 saved noises per state, full 50-step chunks. Push: noise dim 6 += alpha x grip template on every row (`decision_points` / `scripted_command`; `scripted_command` used 0.35). 'earlier' = toward the switch (close if open, open if closed), 'later' = away from it. tau = first step with the other gripper state. Shift = tau(pushed) - tau(natural) for the same noise. Height = hand z at the switch relative to the chunk start (cm, `vlm_planner` mapper).

| push | alpha | switch within 8 steps | switch within the chunk | tau median | shift median (IQR) | earlier / later | switches created / cancelled | hand z at switch cm | hand speed at switch cm/step | path gap aligned at switch / same step cm |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| natural | 0 | 96% | 100% | 2 | +0 (+0, +0) | 0% / 0% | 0% / 0% | +0.00 | 0.43 | - |
| earlier | 0.1 | 99% | 100% | 1 | +0 (-1, +0) | 35% / 0% | 0% / 0% | +0.00 | 0.43 | 0.25 / 0.16 (n=314) |
| earlier | 0.2 | 100% | 100% | 0 | +0 (-2, +0) | 49% / 0% | 0% / 0% | +0.00 | 0.44 | 0.28 / 0.22 (n=437) |
| earlier | 0.35 | 100% | 100% | 0 | -1 (-3, +0) | 60% / 0% | 0% / 0% | +0.00 | 0.46 | 0.32 / 0.26 (n=538) |
| earlier | 0.5 | 100% | 100% | 0 | -2 (-4, +0) | 65% / 0% | 0% / 0% | +0.00 | 0.49 | 0.40 / 0.28 (n=580) |
| earlier | 1 | 100% | 100% | 0 | -2 (-4, +0) | 68% / 0% | 0% / 0% | +0.00 | 0.50 | 0.43 / 0.30 (n=608) |
| later | 0.1 | 85% | 100% | 4 | +0 (+0, +2) | 0% / 41% | 0% / 0% | -0.61 | 0.43 | 0.31 / 0.17 (n=371) |
| later | 0.2 | 73% | 99% | 5 | +1 (+0, +4) | 0% / 63% | 0% / 1% | -1.10 | 0.42 | 0.37 / 0.24 (n=569) |
| later | 0.35 | 53% | 98% | 7 | +3 (+1, +9) | 0% / 79% | 0% / 2% | -1.61 | 0.36 | 0.55 / 0.27 (n=711) |
| later | 0.5 | 35% | 93% | 9 | +6 (+3, +18) | 0% / 84% | 0% / 7% | -1.85 | 0.32 | 0.71 / 0.29 (n=748) |
| later | 1 | 1% | 37% | 20 | +17 (+7, +25) | 0% / 36% | 0% / 63% | +1.40 | 0.61 | 1.32 / 0.33 (n=303) |

Reading: if the push only moves the timing, the shift is a few steps, few switches are created or cancelled, and the hand path aligned at the new switch matches the natural path aligned at the natural switch (small 'aligned' gap, larger 'same step' gap). If the push makes the gripper switch at a different point of the motion (e.g. closes in the air), the height and speed at the switch change and the aligned gap stays large.
