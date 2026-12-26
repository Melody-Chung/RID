# A small noise push at pi0's decision points

**In short.** For the gripper decision a push of the noise works better than a residual (0.85 against 0.46). For motion decisions the residual works better (0.92 against 0.73–0.85).

## Run

```bash
bash experiments/gripper_commands/decision_points/run.sh
```

Needs the closed-loop states of [noise_action_map/jacobian](../../noise_action_map/jacobian).

## Question

At a decision point pi0's samples split into two modes (two motions, or grasp vs not). `jacobian` found that
noise has the most leverage there. Does a small noise push toward the other mode make pi0 **switch to that mode as a
whole**, so the result is still one of pi0's own actions, where an action residual with the same intent only shifts
the current action into something pi0 would not produce? If so, this is the first thing noise steering does that a
residual cannot.

## Design

([DESIGN](DESIGN.md); pi0-LIBERO, offline on saved observations, one step, no simulator)
- The 41 decision points of the `jacobian` collection (libero_90 tasks 58 / 46 / 33; "real choice" as in `primitives`/`jacobian`);
  39 remain decision points after re-decoding: 13 motion splits, 26 gripper splits. Each gives two cases (from the
  representative sample of mode A toward mode B, and back): 78 cases.
- Arms, at strength α = fraction of the gap to the target mode (0.1–2):
  - **action residual**: add α × the gap to the executed 8 steps (xyz via the `vlm_planner` calibration; gripper command
    shifted by α × the difference of the modes' mean gripper command);
  - **noise, our map**: the `vlm_planner` open-loop mapper's push for the same command (gripper: α × the `direction_templates` grip template);
  - **noise, state's Jacobian**: ridge solution through this state's own finite-difference Jacobian (the best a linear
    map can do);
  - **noise, random direction**: same norm as "our map" (control: does the direction matter?);
  - **best of 16**: 16 fresh samples, keep the one nearest the target mode (16× decoding).
- **Success** = the result is nearer the target mode's centre than the start mode's, and its 8-step action is as close
  to one of pi0's 32 samples as pi0's own samples are to each other (95th percentile).
- Each arm is compared at its own best α (the same α means a different amount of change per arm); a second view
  compares at matched action change.
- Sanity: deterministic; α = 0 returns the start sample exactly; re-decoding the float16-stored noises changes some
  borderline samples (max 0.89 on one gripper element), so modes were recomputed from the re-decoded samples.

## Results

(78 cases; success at each arm's best α, with the noise energy |z|²/n there, prior 1 ± 0.08)

| Decision | Action residual | Noise, our map | Noise, state's Jacobian | Noise, random | Best of 16 |
|---|---:|---:|---:|---:|---:|
| Motion (26 cases) | **0.92** (α 0.75) | 0.73 (α 0.35; 1.14) | 0.85 (α 0.75; 1.00) | 0.23 | 0.96 |
| Gripper (52 cases) | 0.46 (α 2) | **0.85** (α 0.35; 1.23) | 0.50 (α 1.5) | 0.23 | 1.00 |
| All (78) | 0.56 | **0.81** | 0.59 | 0.23 | 0.99 |

- **Gripper**: the residual reaches the other mode (94 % at α = 1) but only 44 % of those results are one of pi0's own
  actions; the noise push reaches it in 100 % with 85 % on pi0's distribution. Per state, the noise is better in 15 of
  26 gripper states and worse in 1.
- At the smallest push (α = 0.1, a shift of norm 2.4 along one noise direction, |z|²/n = 1.01, inside the prior band)
  the noise already flips 58 % of the gripper decisions, all onto pi0's distribution.
- **Motion**: no switching. The noise moves the hand in proportion to the push (position along the A→B axis
  ≈ 2.5 α with our map; the map's gain at decision points is about 2.5× its calibration), and past the target it
  leaves pi0's distribution, like the residual. The state's own Jacobian behaves like the residual (0.85 vs 0.92).
- At matched action change, motion: noise 0.89–0.95 vs residual 0.79 (0.5–1 units); gripper (2–8 units, where the
  gripper flips): noise 0.64–0.73 vs residual 0.40.
- The direction matters: a random push of the same norm succeeds in at most 23 %.
- Half of fresh samples are already in the target mode, so picking among a few samples nearly always works (0.99).

<p><img src="../../../results/gripper_commands/decision_points/fig_alpha.png" width="100%" alt="decision_points success versus strength"></p>
<p><img src="../../../results/gripper_commands/decision_points/fig_matched.png" width="100%" alt="decision_points success at matched action change"></p>

## Conclusion

- **For grasp / no-grasp decisions, a small noise push does what a residual does not**: pi0 switches to its own
  grasp (or no-grasp) action, whereas changing only the gripper command leaves the rest of the action in the old mode
  (an in-between action in more than half of the cases). The push can be small enough to keep the noise typical.
  Our calibrated map beats the state's own linear Jacobian here: the gripper response is nonlinear (`jacobian`).
- **For motion decisions there is no such effect**: the noise acts as a proportional push, and the residual is as
  good or better while being exact and cheaper.
- Selection (best of N) is the upper bound and is cheap at decision points, because both modes are common in pi0's
  samples.
- Next: whether the switch holds in closed loop (`droid_inversion`: a mode does not persist through a reused noise, so the
  push would be repeated each step), and whether the same holds for in-distribution truncated sampling toward a target
  (sample the noise from N(0, I) restricted to z·v ≥ c, one planner call).

## Caveats

Open loop, one step, 39 states from 3 tasks (31 from pi0-alone episodes). The residual's gripper change is a
constant offset over the 8 steps, as a planner would command it; why its results leave pi0's distribution (gripper
timing vs the arm part of the action) was not decomposed. "Success" judges similarity to pi0's own samples, not
task success.

Files: [summary.md](../../../results/gripper_commands/decision_points/summary.md), [summary.json](../../../results/gripper_commands/decision_points/summary.json). Code:
`experiments/gripper_commands/decision_points/` (`collect.py`, `analyze.py`).
