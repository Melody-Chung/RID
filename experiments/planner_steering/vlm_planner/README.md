# A VLM planner steers pi0 through the noise mapper

**In short.** A planner that writes short commands solves an unseen task that pi0 alone solves in 11 of 50 starts: **50/50 through the noise, 49/50 with the same offset added to the action**. Over four tasks neither route is ahead.

## Run

```bash
bash experiments/planner_steering/vlm_planner/run.sh mapper_accuracy      # scripted commands, no VLM
bash experiments/planner_steering/vlm_planner/run.sh v3                   # live VLM, 5 start states
bash experiments/planner_steering/vlm_planner/run.sh n50                  # the other 45 start states
bash experiments/planner_steering/vlm_planner/run.sh four_tasks
bash experiments/planner_steering/vlm_planner/run.sh planner_error        # oracle planner with injected errors, no VLM
```

The live planner needs a VLM login ([docs/INSTALL.md](../../../docs/INSTALL.md)); model names are arguments.

## Question

Can a high-level planner steer frozen pi0 on unseen tasks by short commands that are turned into
noise, with no training and no inversion at test time?

## Design

- Closed loop: at each segment the planner writes commands such as `dx+3cm dy-2cm 8step grip=close`. The offset
  is **on top of** pi0's own motion. The mapper turns it into a noise push, adds it to fresh N(0, I) noise, pi0
  decodes, the segment is executed, then pi0 re-plans.
- Arms: **baseline** (pi0 alone), **noise** (the method), **direct** (the same offset added to pi0's actions = the
  planner's upper bound, which isolates the mapper).
- Mapper versions: open loop (`direction_templates` template magnitudes) → **closed-loop solve** (decode, compare the executed rows'
  action offset with the request, correct each axis by its secant slope; pi0 forward passes only, up to 5
  iterations, uncommanded axes held at 0) → **row-wise solve** (every executed row, not only the mean) with a
  gripper latch (close / open stays until changed).
- Without an LLM: a fixed script for mapper A/B; the oracle with injected planner error (0 / 2 / 4 cm per grasp
  attempt; 0 / 20 / 40° direction error for qualitative commands) and two soft arms that let pi0 keep control
  within 2 cm (`direct_soft` scales the offset, `noise_select` picks among pi0 samples × push strengths).
- Qualitative commands: Astra gives a direction (up to three of ±x, ±y, up, down) and a strength
  (slight / moderate / strong / stop), never centimetres; one pi0 decode per 8-step chunk.

## Results

Mapper accuracy (scripted commands, tasks 46 / 0, 2 episodes each; offset ratio = executed action offset / request):

| Mapper | Offset ratio median | Within 10% | Leak median | Row error median |
|---|---|---:|---:|---:|
| open loop | 0.75 / 1.43 | 21% / 26% | 0.009 / 0.024 | — |
| solve, 3 iterations | 0.98 / 1.00 | 76% / 63% | 0.008 / 0.012 | — |
| solve, 5 iterations (mean) | 0.95 / 0.98 | 94% / 87% | 0.008 / 0.011 | 0.026 / 0.033 |
| solve, 5 iterations (row-wise) | 0.99 / 0.98 | 86% / 84% | 0.008 / 0.009 | 0.016 / 0.018 |

With Astra:

| Run | Episodes | Task 46: baseline / noise / direct | Task 0: baseline / noise / direct | Noise offset ratio |
|---|---:|---|---|---|
| round 1, open-loop mapper | 3 | 1/3 / 2/3 / 3/3 | 0/3 / 3/3 / 3/3 | 1.46 / 1.80 (overshoot) |
| v2, closed-loop solve (seeds 100–104) | 5 | 2/5 / 2/5 / — | 0/5 / 3/5 / — | 0.99 / 1.00 |
| v3, row-wise solve + gripper latch + revised prompt (seeds 100–104) | 5 | — / **5/5** / **5/5** | — | 0.97 |
| task 58, qualitative commands (seeds 100–102) | 3 | 0/3 / **3/3** / **3/3** | — | — |

- v3 noise and direct both finish task 46 in 103 steps on average (v2 baseline: 326 steps, 2/5); sign correct 100%,
  leak onto uncommanded axes median 0.008 env units.
- Round 1 `noise_refine` (one solve iteration): task 46 1/3, task 0 3/3, offset ratio 1.03.

n = 50 (2026-12-20, [plan](DESIGN_50_starts.md)): the v3 settings on all 50 official start states of task 46. The prompt and
the gripper latch had been tuned on seeds 100–104, so the 45 new starts are also given alone.

| Arm (same starts) | all 50 starts (95 % interval) | 45 new starts | median steps of the successes | Astra calls per episode |
|---|---|---:|---:|---:|
| pi0 alone | 11/50 = 0.22 (0.13–0.35) | 9/45 | 190 | – |
| Astra + noise | **50/50 = 1.00** (0.93–1.00) | 45/45 | 102 | 11.6 |
| Astra + residual (direct) | **49/50 = 0.98** (0.90–1.00) | 44/45 | 102 | 12.4 |

- Steering helps: 39 (noise) and 38 (residual) starts are solved only with it, none only without it (exact McNemar p < 1e-11 for both).
- Noise vs residual: one start apart (seed 140), p = 1, no difference.
- Astra gets the exact object positions from the simulator. More tasks under the same protocol: [four tasks](#four-tasks-50-start-states-each).

Planner swap (2026-12-13): the same two final runs with **gpt-6.1-sol, low reasoning effort** instead of gpt-6-astra /
medium (same seeds, prompts and mapper; pi0-alone baselines reused):

| Run | Planner | noise | direct | Mean steps (noise / direct) | Planner calls per episode (noise / direct) | "strong" share of commands |
|---|---|---:|---:|---|---|---|
| task 46, v3 (seeds 100–104) | astra / medium | 5/5 | 5/5 | 103 / 103 | 9.6 / 9.8 | — |
| | **sol-6.1 / low** | **5/5** | **5/5** | 127 / 155 | 10.4 / 11.8 | — |
| task 58, qualitative (seeds 100–102) | astra / medium | 3/3 | 3/3 | 288 / 280 | 19.3 / 18.7 | 41 % / 36 % |
| | **sol-6.1 / low** | **0/3** | **1/3** | 400 / 325 | 20.3 / 18.7 | 77 % / 52 % |
| | **sol-6.1 / medium** | **0/3** | **2/3** | 400 / 325 | 21.7 / 21.3 | — |

- Task 46 (centimetre commands) is unchanged in success, 20–50 % slower.
- Task 58 (qualitative commands: direction + strength) collapses: sol-6.1 / low picks "strong" twice as often, knocks the
  ketchup over during the approach (seed 100 on its first command), then chases it for the rest of the episode. The
  failure is the planner's, in both arms, not the noise mapper's (direct fails as well).
- sol-6.1 / medium recovers only partly (noise 0/3, direct 2/3): the model, more than the effort, explains the drop.

Planner-error stress test (oracle, task 46; success out of 8 per cell, qualitative: out of 10):

| Planner error | direct | noise | direct_soft | noise_select |
|---|---:|---:|---:|---:|
| 0 cm | 8/8 | 8/8 | 8/8 | 8/8 |
| 2 cm | 3/8 | 4/8 | 3/8 | 2/8 |
| 4 cm | 0/8 | 1/8 | 1/8 | 3/8 |

| Direction error (qualitative commands) | direct_q | noise_q |
|---|---:|---:|
| 0° | 7/10 | 6/10 |
| 20° | 7/10 | 8/10 |
| 40° | 4/10 | 4/10 |

Contact-task oracle check (direct arm, no error, 2 episodes): close the top drawer 2/2 (task 0) and 1/2 (task 28),
turn on the stove 1/2 (task 20), close the microwave 2/2 (task 33).

## Conclusion

- The untrained mapper is accurate once it solves at each segment with pi0's own forward passes: offset ratio
  0.97–1.00, almost no leak, gripper commands followed.
- With a planner, noise steering solves unseen tasks pi0 fails alone (46: 50/50 vs 11/50; 0: 3/5 vs 0/5; 58: 3/3 vs
  0/3), and it **matches but does not beat** adding the same offset to the actions.
- The hoped-for benefit, pi0's own grasping absorbing planner error inside the noise, is not visible: with 2–4 cm
  or 20–40° of error the arms are within one or two episodes of each other (n = 8–10).

Files: round 1 [baseline](../../../results/planner_steering/vlm_planner/round1/baseline/summary.md), [noise](../../../results/planner_steering/vlm_planner/round1/noise/summary.md),
[direct](../../../results/planner_steering/vlm_planner/round1/direct/summary.md), [noise_refine](../../../results/planner_steering/vlm_planner/round1/noise_refine/summary.md);
mapper A/B [open loop](../../../results/planner_steering/vlm_planner/mapper_accuracy/open_loop/summary.md), [solve 3](../../../results/planner_steering/vlm_planner/mapper_accuracy/solve_3/summary.md),
[solve 5](../../../results/planner_steering/vlm_planner/mapper_accuracy/solve_5/summary.md), [mean](../../../results/planner_steering/vlm_planner/mapper_accuracy/solve_5_mean/summary.md), [rows](../../../results/planner_steering/vlm_planner/mapper_accuracy/solve_5_rows/summary.md);
[v2 baseline](../../../results/planner_steering/vlm_planner/v2/baseline/summary.md), [v2 noise](../../../results/planner_steering/vlm_planner/v2/noise/summary.md),
[v3 noise](../../../results/planner_steering/vlm_planner/v3/noise/summary.md), [v3 direct](../../../results/planner_steering/vlm_planner/v3/direct/summary.md), [n = 50](../../../results/planner_steering/vlm_planner/n50/summary.md);
stress [direct](../../../results/planner_steering/vlm_planner/planner_error/direct/summary.md), [noise](../../../results/planner_steering/vlm_planner/planner_error/noise/summary.md),
[direct_soft](../../../results/planner_steering/vlm_planner/planner_error/direct_soft/summary.md), [noise_select](../../../results/planner_steering/vlm_planner/planner_error/noise_select/summary.md);
qualitative [direct_q](../../../results/planner_steering/vlm_planner/direction_words_task46_oracle/direct/summary.md), [noise_q](../../../results/planner_steering/vlm_planner/direction_words_task46_oracle/noise/summary.md),
task 58 [baseline](../../../results/planner_steering/vlm_planner/direction_words_task58/baseline/summary.md), [noise](../../../results/planner_steering/vlm_planner/direction_words_task58/noise/summary.md), [direct](../../../results/planner_steering/vlm_planner/direction_words_task58/direct/summary.md);
planner swap to sol-6.1 / low [v3 noise](../../../results/planner_steering/vlm_planner/planner_swap/task46_low_noise/summary.md), [v3 direct](../../../results/planner_steering/vlm_planner/planner_swap/task46_low_direct/summary.md),
[q58 noise](../../../results/planner_steering/vlm_planner/planner_swap/task58_low_noise/summary.md), [q58 direct](../../../results/planner_steering/vlm_planner/planner_swap/task58_low_direct/summary.md);
sol-6.1 / medium [q58 noise](../../../results/planner_steering/vlm_planner/planner_swap/task58_medium_noise/summary.md), [q58 direct](../../../results/planner_steering/vlm_planner/planner_swap/task58_medium_direct/summary.md);
contact oracle [0](../../../results/planner_steering/vlm_planner/contact_check/task0/summary.md), [20](../../../results/planner_steering/vlm_planner/contact_check/task20/summary.md), [28](../../../results/planner_steering/vlm_planner/contact_check/task28/summary.md),
[33](../../../results/planner_steering/vlm_planner/contact_check/task33/summary.md). GIFs and per-segment logs are local in `runs/planner_steering/vlm_planner/`.

## Four tasks, 50 start states each

The same protocol on two tasks pi0 was trained on and two it was not ([plan](DESIGN_four_tasks.md)).

| Task | pi0 alone | VLM + noise | VLM + residual | Residual against noise: only residual / only noise, p |
|---|---:|---:|---:|---|
| LIBERO-Object, soup → basket (seen) | 50/50 | 50/50 | 49/50 | 0 / 1, 1 |
| LIBERO-Object, ketchup → basket (seen) | **50/50** | 44/50 | 38/50 | 5 / 11, 0.21 |
| LIBERO-90, soup → basket (unseen) | 11/50 | **50/50** | 49/50 | 0 / 1, 1 |
| LIBERO-90, ketchup → tray (unseen) | 0/50 | **45/50** | **45/50** | 4 / 4, 1 |
| LIBERO-Goal, bowl → plate (seen), stopped after 30 | 28/30 | 12/30 | 15/30 | 8 / 5, 0.58 |

- **Unseen tasks**: steering takes pi0 from 11 and 0 successes to 45–50, by either route.
- **Seen tasks**: pi0 needs no help, and steering can hurt (ketchup, bowl). The bowl task was stopped early and replaced; it is not in the pooled test.
- **Noise against residual**, pooled over the four finished tasks: 17 starts solved only with the noise, 9 only with the residual (exact McNemar p = 0.17). No difference shown.

Files: [summary.md](../../../results/planner_steering/vlm_planner/four_tasks/summary.md)
