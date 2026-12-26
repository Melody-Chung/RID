# `scene_change`: does the noise map survive new lighting, a moved camera and distractors?

Written 2026-12-23, before any run. Fills the gap "not tested: lighting, camera changes or distractors" of the earlier experiments.

## Question
The noise templates (`direction_templates`: mean noise change per direction) work at new states and on an unseen task. Do they still work when only the **picture** changes?

## Design
pi0-LIBERO, `libero_goal` 0 (as `direction_templates` / `template_transfer`), held-out initial states 13–25, up to 4 states per episode (t = 0, 10, 20, 30), 50 states. At every state the robot, the objects and the fresh noise are the same; four pictures of it:

| condition | change |
|---|---|
| `clean` | none |
| `light` | all lights and the headlight at 35 %, the light moved to the side |
| `camera` | scene camera moved 10 cm sideways and turned by 5° (wrist camera unchanged) |
| `clutter` | 4 more objects on the table (ketchup, soup can, tomato sauce, pudding), 10–25 cm from the workspace centre; parked out of view in the other conditions |

The rollout between states always follows the clean picture, so the conditions stay paired.

## Measures
- **M1, told apart** (`direction_templates`'s measure): own chunk + 0.25 along each of 14 directions, inverted (FlowDAgger) on the changed picture; dz = z_direction − z_none; nearest **`direction_templates` template** (made on clean pictures, initial states 0–12) by cosine.
  `direction_templates` itself: 0.961 (leave one episode out).
- **M2, moves the right way** (`template_transfer`'s measure): fresh noise + `direction_templates` template, no inversion, 10 steps executed; hit = the dominant motion axis is the asked one. Control: the same offset added to the actions (`direct`). `template_transfer`: 0.926 against 0.929.
- **Strength of the change** (is the test hard enough?): change of pi0's own chunk with the same noise, clean against changed picture, in cm over 10 steps, next to the change caused by another ordinary noise; and pi0's own success from the
  start in 20 episodes per condition (clean: 1.00 in `baseline`).

## Rule, per changed condition (paired bootstrap over episodes)
"The map holds" if the 95 % interval of (condition − clean) stays above −0.10 for M1 **and** M2. "It breaks" if an interval lies fully below −0.10. Otherwise "not decided".

## Caveats
One task, one strength per change, pi0 only, short open-loop pushes. Simulated changes. The noise template is compared on pi0's reaction, not on task success under steering.
