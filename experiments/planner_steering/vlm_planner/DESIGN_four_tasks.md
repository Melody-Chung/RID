# `vlm_planner`, four tasks: two seen, two unseen, Astra live, n = 50 each (2026-12-20)

**Question**: does steering help on single, named tasks, and is the residual at least as good as the noise there? For the bar
one chart (x-axis = task name with seen / unseen).

| tag | task | pi0's training suites | max steps | pi0 alone before this run |
|---|---|---|---:|---|
| `l90_46` | LIBERO-90 #46 soup -> basket | unseen | 400 | 2/5; the n = 50 run is `DESIGN_50_starts.md` |
| `l90_58` | LIBERO-90 #58 ketchup -> tray | unseen | 400 | 0/20 (`truncated_noise`) |
| `obj_0` | LIBERO-Object #0 soup -> basket | seen | 400 | not measured, expected near 1 |
| `l10_8` | LIBERO-10 #8 both moka pots on the stove | seen | 520 | 60/160 (`subtask_order`) |

"Unseen" means the task is not in the four suites pi0-LIBERO was trained on; similar skills and objects are.

**Control / treatment**: pi0 alone · Astra + noise · Astra + residual, all settings as in `DESIGN_50_starts.md`. The only change: on seen
tasks the planner prompt says that the task IS in pi0's training data (`--seen`); the old sentence would be false.

**Episodes**: seeds 100–149 = the 50 official start states, in 5 blocks of 10; each block runs all tasks and all arms, so a stop
(Astra usage limit) leaves the same n for every task. 3 tasks x 3 arms x 50 = 450 episodes.

**Smoke** (seeds 150, 151: not counted): `obj_0` one start per arm; `l10_8` two starts for noise and for residual. Astra has never
done a task with two objects.

**Task choice, fixed before the smoke**: `l10_8` stays if at least 1 of its 4 steered smoke episodes succeeds (either arm counts).
Otherwise it is replaced by LIBERO-10 #6 (mug on the plate, pudding to its right; pi0 127/160) with the same smoke rule. After the
smoke no task is replaced or dropped, whatever the result.

**Metrics**: task success (Wilson 95 % interval); exact McNemar test on the same starts, per task and pooled over the tasks.

**Decision rule**: per task, as in `DESIGN_50_starts.md` (paired p < 0.05, otherwise "no clear difference"). Near the ceiling a seen task can
only show that steering does no harm.

**Caveats**: the hard seen task had to pass a feasibility check; Astra gets exact positions from the simulator; Astra is not
deterministic; the prompt and the gripper latch were tuned on 5 starts of #46.

**Done when**: `runs/planner_steering/vlm_planner/tasks4_report/summary.md` is written and exported.

## Smoke result (2026-12-20, 18:08)

| candidate | noise | residual | what happened |
|---|---:|---:|---|
| LIBERO-10 #8, two moka pots | 0/2 | 0/2 | the first pot reached the burner in all 4, the second was never placed: the grasp misses or slips until step 520 |
| LIBERO-10 #6, mug and pudding | 0/2 | 0/2 | the mug reached the plate in all 4; in 3 the pudding was put down on the wrong side, in 1 it was never lifted |

By the rule neither is used, and the hard seen task is open. Not a fair test of #6: the planner gets the policy's images,
which are mirrored left-right ([::-1, ::-1] of robosuite's frame). LIBERO's "right of the plate" is +y; Astra put the pudding on the −y
side, which is "right" in the mirrored picture. Tasks without left / right in the instruction (#46, #58, LIBERO-Object #0) are not affected:
targets are given as world positions. Both candidates are long tasks with two objects; pi0 alone was not run in this smoke (`subtask_order`: 60/160, 127/160).

Order now: `obj_0` (one uncounted start per arm first) and `l90_58`, same blocks; a second seen task is added when chosen.

## Second seen task (2026-12-20, 23:54; chosen before any run of it)

| tag | task | suite | max steps | pi0 alone before this run |
|---|---|---|---:|---|
| `goal_8` | LIBERO-Goal #8, put the bowl on the plate | seen | 400 | not measured, expected near 1 |

One object, no left / right in the instruction. One uncounted start per arm (seed 150) only checks that the run works: the task stays whatever
that start or the full result shows, also if steering turns out worse than pi0 alone. The two rejected two-object tasks are named wherever the
chart is shown.

## Smoke of goal_8 (2026-12-21, 00:18): pi0 alone 1/1 (90 steps), noise 0/1, residual 0/1

Both steered arms closed the gripper on the bowl 8 to 10 times and never lifted it. The bowl is 10.7 cm wide, the gripper opens about 8 cm; the planner
prompt tells Astra to put the fingers around the object, and pi0 alone takes the rim. So this prompt only fits objects narrower than the
gripper (soup, ketchup), for both arms alike. Seed 150 of `obj_0`: pi0 1/1, noise 0/1, residual 1/1.

Change of order only: `goal_8` now runs after all blocks of `obj_0` and `l90_58`, still before `vlm_command`, to leave time to decide before
about 9 h and 3,000 Astra calls go into it. Its pi0-alone block s100 is kept.

## Bowl replaced by LIBERO-Object #4 (2026-12-21, 13:50; chosen before any run of it)

| tag | task | suite | max steps | pi0 alone before this run |
|---|---|---|---:|---|
| `obj_4` | LIBERO-Object #4, pick up the ketchup and place it in the basket | seen | 400 | not measured, expected near 1 |

Why: the planner prompt does not fit an object wider than the gripper. The ketchup bottle is 3.7 x 5.6 cm; the same bottle (`l90_58`) and the
same basket (`obj_0`) already work. This is a change of task after part of the bowl result was seen, so the bowl is reported next to the chart:
it had started at 07:32 and the runs until the switch are kept (when this was written: pi0 alone 38/40, noise 13/34, residual
15/30, so steering made this task worse). `goal_8` gets its own row in the summary, on the starts common to the three arms, and is not in the
pooled tests. The running block (noise, s130) is finished, not stopped.

`obj_4`: one uncounted start per arm (seed 150), then the same blocks (seeds 100-149, 10 per block, arms in the same order), before `vlm_command`.
No further change of task, whatever the result.

Interruption (2026-12-21, 15:35 and 16:15): `obj_4` residual s100 stopped twice because one Astra call gave no answer within 300 s and the planner did not
ask again (first attempt after 9 starts, all 9 successes; second attempt during the first start). As for every stopped block, all 10 starts are run
again and the broken attempts are kept as `stopped_*`, not counted. The planner now asks the same question again after such a timeout (at most 3 tries;
the simulator waits), for both arms. Resumed at 16:17, still before `vlm_command`.

Paused at 16:40 for a few minutes (is this run needed?) and resumed: without `obj_4` the chart has only one seen task. The attempt at
residual s100 that was running (1 of 10 starts done) is kept as `stopped_*` and all 10 starts are run again. `vlm_command` follows after "T4 PIPELINE DONE".
