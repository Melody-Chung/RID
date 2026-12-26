# `jacobian` follow-up: gripper cross-coupling as flips

`jacobian` follow-up (2026-12-19): gripper cross-coupling counted as flips, not as a norm ratio.

`grip_cross` in analyze_jac.py (|J(non-gripper noise -> gripper)| / |J(gripper noise -> gripper)|, median 2.37) is
misleading: the gripper column of J is almost all zeros with rare large jumps (a switch), so its norm is a floor that
is about the same for every input dim, and six equal floors give sqrt(6) ~ 2.45. Here instead:
  flip share   fraction of states where pushing noise dim d (rows 0-9, by h) changes some gripper action of rows 0-15
               by more than THR * h (|J| > THR), for h = 0.5 and 2.0
  g -> arm     norm of J(gripper noise -> arm dims 0-5) / norm of the arm's own diagonal J(d -> d), d = 0-5

Gripper column of J (h = 0.5), all states: median abs 0.0017, share exactly 0 0.21, max 4.06 (arm x -> x: median abs 0.0105).

| push h | group | states | flip from x | flip from y | flip from z | flip from rx | flip from ry | flip from rz | flip from g | g noise -> arm / arm diag |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | all | 517 | 0.03 | 0.02 | 0.03 | 0.02 | 0.02 | 0.02 | 0.12 | 0.14 |
| 0.5 | free space | 268 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.07 | 0.13 |
| 0.5 | grasp | 24 | 0.12 | 0.04 | 0.08 | 0.04 | 0.04 | 0.00 | 0.46 | 0.61 |
| 0.5 | decision point | 41 | 0.07 | 0.02 | 0.12 | 0.02 | 0.02 | 0.05 | 0.39 | 0.31 |
| 2.0 | all | 517 | 0.08 | 0.03 | 0.06 | 0.03 | 0.03 | 0.03 | 0.28 | 0.08 |
| 2.0 | free space | 268 | 0.03 | 0.03 | 0.04 | 0.02 | 0.01 | 0.02 | 0.20 | 0.07 |
| 2.0 | grasp | 24 | 0.29 | 0.08 | 0.25 | 0.04 | 0.04 | 0.04 | 0.75 | 0.48 |
| 2.0 | decision point | 41 | 0.20 | 0.05 | 0.24 | 0.05 | 0.05 | 0.07 | 0.68 | 0.32 |
