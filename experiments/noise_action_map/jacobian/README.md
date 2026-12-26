# The noise → action Jacobian during a task

**In short.** Near-diagonal and local in time in every phase. At grasp and decision points the gain doubles and the map is less linear. The disagreement between pi0's samples only tells the phase, so it is no trigger for calling a planner.

## Run

```bash
bash experiments/noise_action_map/jacobian/run.sh
```

The trigger analysis also reads the states of [policy_modes/primitives](../../policy_modes/primitives). The 517 states saved here are reused by several other experiments.

## Question

`template_transfer` and `row_profile` found that noise dim d acts like action dim d, but mostly in free space. Does that hold
near contact, at the grasp and at decision points? And is the disagreement among pi0's own samples a usable
signal for when to call the planner?

## Design

- **Part 1**: the `primitives` collector (tasks 58, 46, 33; oracle and pi0-alone drivers; 3 episodes each; 517 states)
  plus a finite-difference Jacobian of pi0's normalized action chunk with respect to the noise: inputs noise
  rows 0–9 × dims 0–6, outputs action rows 0–15 × dims 0–6, step h = 0.5 and 2.0. Metrics: share on the
  matching dim, share on the same row / within ±2 rows / ≥ 5 rows later, gain ‖J‖, nonlinearity
  ‖J(h=2) − J(h=0.5)‖ / ‖J(h=0.5)‖, effective rank. Split by phase, contact and decision points (`primitives`'s real
  choice).
- **Part 2** (offline, on the `primitives` and `jacobian` data): disagreement features of pi0's K samples (spread, PC1, gripper
  split, bimodality) against "needs help" labels: `wrong_dir` (oracle states: pi0's move makes < 30% of the
  oracle's progress or the gripper differs) and `away` (pi0 alone moves away from the object or container).

## Results

Part 1 (medians):

| Group | States | Matching dim | Same row / ±2 rows / ≥ 5 later | Gain | Nonlinearity | Eff. rank | Sample spread (cm) |
|---|---:|---:|---|---:|---:|---:|---:|
| all | 517 | 0.84 | 0.32 / 0.84 / 0.06 | 0.80 | 0.33 | 16.9 | 0.36 |
| free space | 268 | 0.84 | 0.31 / 0.83 / 0.06 | 0.78 | 0.30 | 17.4 | 0.37 |
| near object | 108 | 0.86 | 0.34 / 0.86 / 0.05 | 0.90 | 0.38 | 15.3 | 0.38 |
| grasp | 24 | 0.82 | 0.34 / 0.88 / 0.04 | **1.41** | **0.84** | **8.4** | 0.39 |
| carry | 75 | 0.77 | 0.30 / 0.79 / 0.10 | 0.51 | 0.42 | 23.3 | 0.26 |
| contact | 142 | 0.81 | 0.34 / 0.85 / 0.06 | 0.68 | 0.40 | 18.6 | 0.30 |
| decision point | 41 | 0.81 | 0.34 / 0.84 / 0.04 | **2.14** | **0.81** | **9.4** | 0.64 |

- Cross-dim coupling stays ≤ 0.2 of the diagonal; the largest terms are near contact (z → gripper 0.20,
  ry → rz 0.17).
- The gripper acts as a switch, not a linear dim: its column of J is mostly zero (median |J| 0.0017, 21 % exactly 0,
  max 4.1). Counted as flips (a push on one noise dim changes some gripper action by > 0.2 × the push; follow-up
  2026-12-19, [grip_flip.md](../../../results/noise_action_map/jacobian/collect/grip_flip.md)), it is still controlled mainly by its own noise dim, and the
  cross-coupling appears only near the grasp:

  | push | group | flips from own dim (g) | from x | from z | from y / rotations | gripper noise → arm, / arm's own diagonal |
  |---|---|---:|---:|---:|---:|---:|
  | 0.5 | free space (268) | 0.07 | 0.01 | 0.01 | 0.01 | 0.13 |
  | 0.5 | grasp (24) | 0.46 | 0.12 | 0.08 | 0.00–0.04 | 0.61 |
  | 2 | free space | 0.20 | 0.03 | 0.04 | 0.01–0.03 | 0.07 |
  | 2 | grasp | 0.75 | 0.29 | 0.25 | 0.04–0.08 | 0.48 |
  | 2 | decision point (41) | 0.68 | 0.20 | 0.24 | 0.05–0.07 | 0.32 |

  At the grasp, pushing forward (x) or down (z) makes pi0 change its grasp decision in about a quarter of the states,
  and a gripper push moves the arm too (the whole-mode switch of `decision_points`). *Correction*: an earlier version said the
  gripper responds 2.4× more to the six other noise dims than to its own (`grip_cross`, a ratio of Jacobian norms).
  That ratio is an artefact: on a mostly-zero column every input dim gives about the same small norm, and six equal
  norms give √6 ≈ 2.45.
- Across states the gain rises with pi0's sample spread (Spearman +0.77) and the effective rank falls (−0.65).

Part 2:

| Data | Label | AUC of spread, overall | AUC within phase | Recall when calling at the 30% most-disagreeing states (random = 30%) |
|---|---|---:|---|---:|
| `jacobian` (517 states) | wrong_dir (base rate 50%) | 0.72 | 0.20–0.59 | 43% |
| `jacobian` | away (23%) | 0.37 | 0.33–0.50 | 16% |
| `primitives` (1019 states) | wrong_dir (51%) | 0.74 | 0.34–0.63 | 44% |
| `primitives` | away (22%) | 0.39 | 0.15–0.74 | 21% |

The overall AUC comes from the phase: free-space states have both a high spread and a high wrong_dir rate
(95–96%). Within a phase the spread is near or below chance. At the grasp, the gripper split predicts wrong_dir
on the `primitives` data (AUC 0.92, n = 16).

## Conclusion

- The noise → action map stays near-diagonal and local in time everywhere, contact included: the "noise dim d ≈
  action dim d" picture of `template_transfer` and `row_profile` holds beyond free space. The gripper is a switch rather than a linear dim; it follows its own noise dim, with
  x / z → gripper coupling only near the grasp (a quarter of grasp states at push 2).
- At grasp and decision points noise has the most leverage (gain ×1.8–2.7) but the map is more nonlinear (×2.5)
  and lower-dimensional (rank ~9 vs ~17): where steering matters most, a linear mapper is least accurate.
- pi0's sample disagreement is not a usable "call the planner" trigger beyond telling which phase the robot is in.

Files: [Part 1 Jacobian](../../../results/noise_action_map/jacobian/collect/jacobian_summary.md), Part 2 trigger on [`jacobian` data](../../../results/noise_action_map/jacobian/trigger_jacobian/summary.md)
and [`primitives` data](../../../results/noise_action_map/jacobian/trigger_primitives/summary.md). Raw Jacobians are local in `runs/noise_action_map/jacobian/collect/`.
