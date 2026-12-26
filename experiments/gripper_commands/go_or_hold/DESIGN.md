# `go_or_hold`: Where does a noise command beat an action residual when a VLM gives the commands?

Written 2026-12-21, before any Astra call of this experiment. Commander: `gpt-6.3-astra`, effort medium (as `vlm_command`).

## Question
Earlier experiments mostly found a tie or a loss for the noise when the command is a *position or direction* (`vlm_planner`, `truncated_noise`, `retarget_rl`, `hybrid_gripper`, `direction_only`, `pusht`, `avoiding`).
The remaining chance is a command where the policy itself knows the details. Then the VLM has less to say, and so less to get wrong
("the call is more accurate"), or one call does more ("the call is more effective").

## All candidate conditions
| # | condition | why the noise could win | evidence so far | status |
|---|---|---|---|---|
| 1 | **go / hold on pi0.5-DROID** | the command is one bit; direction, distance and gripper come from the policy | `mode_commitment` R5: at the states with two motion modes, one goes and one hesitates in 69 %. Cached samples below | **this experiment, parts A and B** |
| 2 | "close" called too early | the noise asks for the policy's own grasp, which still moves down first | `scripted_command` from 10 cm: 0.70 vs 0.33, but only through task 46 (19/20 vs 0/20, where pi0 alone also gets 19/20); task 58: 9/20 vs 13/20 for the residual. Worse at 2-5 cm | `vlm_command` part G |
| 3 | speed | the policy speeds up in its own way | `vlm_command` calibration (10 seeds, no VLM): no sign of it (4/10 vs 4/10 and 5/10) | **not tested**: `vlm_command` part T was dropped on 2026-12-21 (`vlm_command` DESIGN, Amendment 2) |
| 4 | **the VLM picks one of the policy's samples** | choosing is easier than measuring; every option is executable | `oracle_selection`: with an oracle 10/10 vs 8/10 for residual candidates | part A (interface N4), part C |
| 5 | wrong calls | a wrong noise call is still one of the policy's actions | `vlm_planner` planner error, `unreliable_commander`: no real advantage (0.87 vs 0.83) | only as an arm of part B |
| 6 | late or single calls (a call takes ~6 s) | the policy re-decodes on the new image, a stored residual is stale | `noise_skills`: success tie, collisions 0.11 vs 0.34; `truncated_noise` tie | `vlm_command`-once (`../vlm_command/DESIGN_once.md`); not repeated here |

Not tested again, because the noise already lost or had nothing to choose: position / direction steering (`vlm_planner`, `truncated_noise`, `retarget_rl`, `hybrid_gripper`, `direction_only`, `pusht`, `avoiding`), "do not
grasp" (`scripted_command`), side vs top grasp (`grasp_words`), order of sub-tasks (`subtask_order`).

Trying many conditions finds a "win" by chance sooner or later. So: every condition is screened first, and a condition only counts after a
**confirmation on new states / seeds**, with the arms and the test fixed here. Every condition tried is reported, also the ones that fail.

## What the cached data say (exploratory, `mode_commitment` cache, no VLM, 184 droid_100 frames x 512 samples)
Go / hold state: 2-means on the 8-step hand displacement, both groups >= 10 %, centres >= 2 cm apart, short mean < half of the long mean.
35 of 184 states (19 %), 22 episodes. The human is nearer "go" in 46 % of them, so "always go" is not the right answer.

Turning a "hold" sample into "go" (medians over the 35 states):

| how | knows | distance to the go centre, cm | Mahalanobis / natural go |
|---|---|---:|---:|
| a go sample of the policy (noise) | one bit | 0.90 | 0.98 |
| hold sample x 2 / x 3 (residual) | one bit | 2.62 / 3.81 | 3.06 / 4.16 |
| hold sample + (go mean - hold mean) (residual) | the exact direction and distance | 0.83 | 1.13 |

So with exact information the residual ties. The noise can only win through the *information the command needs*.

## Part A: which interface makes Astra's call more accurate? (offline, DROID frames)
- States: the 35 go / hold states. Astra sees the front image 1 s ago and now, the wrist image now, the instruction, the hand position now and
  1 s ago, the gripper. The same text and images for every interface; only the question differs. One call per state and interface.
- Interfaces:
  - **N1** (noise): "go or hold?" -> a sample of the policy from that mode.
  - **N4** (noise): four samples of the policy, listed as displacements in cm -> the picked sample.
  - **R3** (residual): the policy's present plan (one random sample) in cm -> a correction in cm, added to it.
  - **R2** (residual, no plan): the displacement in cm -> executed exactly.
  - No extra calls: **R1s**: N1's bit, go = plan x 2.5, hold = plan x 0. **R1m**: N1's bit, go = plan + 3 cm along the mean of 16 samples of the
    policy, hold = plan x 0. These are the strong residual controls with the same call.
  - No VLM: the policy alone, always go, always hold.
- Residual displacements are delivered exactly, which favours the residual.
- Metrics: (1) **error** = distance to the logged human's 8-step displacement (cm), averaged over the policy's samples where there is a draw;
  (2) go / hold accuracy against the human (nearer the go or the hold mean); (3) angle to the human motion when the human goes;
  (4) Mahalanobis distance to the policy's samples.
- **Primary: N1 vs R3 on (1)**, paired by state, bootstrap over episodes. Secondary: N4 vs R3, N1 vs R1m, Holm-corrected.
- Decision: noise better if the 95 % interval of the difference is below 0. This is the screen (A1). Confirmation (A2): new droid_100 frames not used
  before (needs the GPU to find go / hold states), same prompts, same test.

## Part B: closed loop with pi0.5-DROID (GPU, after `vlm_command`)
There is no DROID simulator on this machine (Isaac Sim does not support WSL2). Substitute: a LIBERO scene in robosuite with a Panda, the Robotiq 2F-85 gripper,
joint-velocity control at 15 Hz and a DROID-like shoulder camera and wrist camera.
- **Gate B0**: pi0.5-DROID alone, 10 episodes, one pick task. Go on only if the hand comes within 5 cm of the object in >= 5 of 10 and lifts it in >= 2 of 10.
  Also count go / hold states and how long a hold lasts. If a hold ends by itself at the next chunk, a "go" command can save time but not episodes.
- Start states: the target object is moved by up to 4 cm in x and y and the start posture by up to 0.05 rad, by seed (LIBERO itself does not vary them here).
- Arms (if the gate passes): policy alone; always go through the noise; Astra N1 through the noise; Astra R3; N1's bit as R1m; the *opposite* of N1's bit
  through the noise and as R1m (condition 5). Same seeds for every arm. Metrics: success, steps, collisions.

## Part C: LIBERO screen of condition 4 (GPU, after part B)
- 4: Astra picks one of 4 samples of pi0, drawn as paths, vs one of 4 residual candidates of the same spread (the `oracle_selection` control).
Detailed arms are written here before the first run.

## Decision rule for the whole experiment
A condition is "noise > residual" only if the screen and the confirmation both have the 95 % interval on the noise's side, **against the best residual
control**, not only against the weakest one. "Noise >= residual": lower end above -0.10 in success (closed loop), as in `vlm_command`.

## Caveats known in advance
- droid_100 is part of DROID, which pi0.5-DROID was trained on. Its go samples may fit the human because it has seen these episodes. Part A therefore favours
  the noise, and only part B can show a benefit in a task.
- The logged human also pauses; "the human moved" is not the same as "moving was right".
- The go / hold choice exists at 19 % of the states. Elsewhere the noise has nothing to choose, while a residual still works.
- The part B scene is outside the policy's training images; a failed gate says nothing about real DROID.

## Result of A1 (2026-12-21, 35 states, 22 episodes, 140 calls) and what follows; written before B0 has run
- **Primary: no difference.** N1 (go / hold through the noise) minus R3 (correction in cm, residual): -0.12 cm, 95 % interval -0.78 to +0.65.
- **Astra's one bit carries almost no information here**: it says "go" at 32 of 35 states and is on the human's side in 0.49 (always go 0.46, always hold 0.54).
- Picking one of four samples (N4) is not better than a random one of the four (-0.10 cm, -0.68 to +0.35). N4 minus R3: -0.53 cm (-1.02 to +0.01), p 0.056, Holm 0.10.
- No interface with Astra beats the policy without any command (4.13 cm; N1 4.51, N4 4.10, R3 4.63, R2 5.42).
- With the *same bit*, the noise is a better way to carry it out than the simple residuals: x 2.5 / x 0 8.31 cm (extra comparison, not in the Holm family), +3 cm along the
  policy's mean 5.53 cm (p 0.052, Holm 0.10).
- Limit: when a person pauses may not be visible in the images at all. A1 cannot tell "Astra judges badly" from "nobody could judge this".

**Consequences**
1. Conditions 1 and 4 fail the offline screen. The confirmation A2 is not run: there is no win to confirm.
2. B0 still runs (20 min), because it answers a different question: does pi0.5-DROID get *stuck* in a hold? Then "go" is the right command whenever the hand stands still,
   and Astra does not need to judge fine timing.
3. The arms of part B run only if B0 passes its gate **and** the hand stands still (less than 1 cm per chunk) for 3 or more chunks in a row (1.6 s) before the
   first lift in at least 3 of 10 episodes **and** a go sample exists (go / hold split, K = 16) in at least a third of those chunks. Otherwise the go / hold line stops here.
