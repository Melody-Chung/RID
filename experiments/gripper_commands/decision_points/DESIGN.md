# `decision_points`: A gentle noise nudge at decision points versus an action residual (pi0-LIBERO)

## Question
At a decision point pi0's samples split into two modes (two motions, or grasp vs not), and `jacobian` found that there the
noise has about twice the leverage (gain 2.14 vs 0.78 in free space) and a lower-dimensional, nonlinear effect (rank
about 9, nonlinearity 0.81). Hypothesis: a small push of the noise through our map toward the other mode makes pi0
**switch to that mode as a whole**: the result is still one of pi0's own actions. An action residual of the same size
instead adds an offset to the current mode and gives an in-between action that pi0 never produces.

If true, this is the first case where noise steering does something a residual cannot. If the noise nudge behaves like
the residual (a proportional shift, off pi0's distribution), `vlm_planner`'s conclusion holds here too: use the residual.

## Data (offline, no simulator)
- `jacobian` collection (`runs/noise_action_map/jacobian/collect`): libero_90 tasks 58 / 46 / 33, oracle and pi0-alone episodes, 517
  states with saved observation (front, wrist, state), prompt and 32 sampled noises.
- Decision points = `primitives`/`jacobian` "real choice" (`jacobian/trigger.py: features`: 2-means on 8-step hand
  displacement + 3·gripper sign, minority >= 20 %, centres >= 2 cm apart or different gripper sign): **41 states**
  (13 motion splits, 28 gripper splits). They are recomputed from re-decoded samples.
- Each state gives two cases: start from the medoid of mode A and steer toward mode B, and the reverse (~82 cases).

## Arms (per case; strength α = fraction of the gap to the target mode's centre)
| arm | what is changed | map |
|---|---|---|
| `residual` | env action, rows 0–7: + α·Δ (xyz from the displacement gap via the `vlm_planner` calibration, gripper from the gap in mean gripper command) | none |
| `noise_map` | noise: the `vlm_planner` open-loop mapper's push for the same command (same push on every row, dims 0–2; gripper: α·the `direction_templates` grip template) | calibrated diagonal map ("our map") |
| `noise_jac` | noise rows 0–9, dims 0–6: ridge solution of J·δz = the residual's internal action change (rows 0–7), J = this state's finite-difference Jacobian at the medoid (h = 0.5) | the state's own linear map (upper bound for a linear map) |
| `noise_rand` | noise: a random push with the same norm and support as `noise_map` | control: does any push flip the mode? |
| `best_of_16` | none: 16 fresh noises, keep the sample nearest the target mode's centre | selection reference (16× decoding cost) |

α ∈ {0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2}.

## Metrics (8 executed steps, env actions)
- **Reached**: the result is nearer the target mode's centre than the start mode's (in the clustering space).
- **Position along the A→B axis** t (0 = start mode, 1 = target mode). A switch shows as t jumping to ~1; a
  proportional shift as t ≈ α.
- **On pi0's distribution** ("on-manifold"): distance of the 8×7 action block to the nearest of the 32 samples,
  divided by the median distance between samples; on-manifold if below the 95th percentile of the same ratio for the
  samples themselves (leave one out).
- **Success** = reached and on-manifold.
- Action change ‖Δa‖ (rows 0–7, env units), so arms can also be compared at equal action change.
- Noise typicality |z|²/n over the action block (rows 0–49, dims 0–6; prior band 1 ± 0.076).
- Split by motion vs gripper decisions.

## Sanity checks
- Re-decoded samples vs the saved `jacobian` actions (float16 noise, expect ~1e-3).
- Determinism (same noise → same action).
- α = 0: every arm returns the start sample.

## Decision rule
- Each arm is compared at its own best α: the same α is a different amount of change per arm (the map's gain at
  decision points is about 2×, `jacobian`), so equal-α comparisons favour the noise. Secondary view: success at matched
  action change ‖Δa‖.
- **Noise wins** if `noise_map` (or `noise_jac`) reaches success in ≥ 50 % of cases at its best α, ≥ 20 points
  above `residual` at its best α (because the residual's results are off-manifold), and ≥ 20 points above
  `noise_rand` at the same α and norm (the direction matters). Then: closed-loop test.
- **Same as residual** if the success curves overlap or both are off-manifold at the α that reaches the target.
- **Map too inaccurate** if `noise_jac` succeeds but `noise_map` does not: the idea needs the state's own map.

## Done when
Smoke (2 states) passes the sanity checks; the full run covers all 41 states; report, figures and the README section
are written.

## Caveats
- Open loop, one step: whether the switch persists is not tested (`droid_inversion`: inverted mode noise does not persist across
  frames, so a real controller would nudge at every step until the state commits).
- 41 decision points from 3 tasks; gripper decisions dominate (28 / 41), and `jacobian` found the gripper responds more
  to the other noise dims than to its own (`grip_cross` 2.4×), which handicaps the diagonal map there.
  *Corrected 2026-12-19*: that ratio was an artefact of a mostly-zero gripper column (≈ √6); counted as flips the
  gripper follows its own noise dim, with x / z coupling only near the grasp (`results/noise_action_map/jacobian/collect/grip_flip.md`).
- "Target mode" is known from pi0's own samples; a planner would give a target position instead. That is equivalent
  for motion splits; for gripper splits it is a grasp / no-grasp command.
