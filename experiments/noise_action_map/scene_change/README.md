# Does the noise map survive a changed scene?

**In short.** Yes, for mild changes: with darker light, a moved camera or four more objects the 14 directions are told apart in 97 % of the cases, as with the clean picture.

## Run

```bash
bash experiments/noise_action_map/scene_change/run.sh
```

Needs the probe of [direction_templates](../direction_templates) (`run_elements.sh`).

## Question

The noise templates of `direction_templates` work at new states and on an unseen task. Do they still work when the robot and the objects stay the same and only the **picture** changes?

## Design

([DESIGN](DESIGN.md); written before any run)
- pi0-LIBERO, the task of `direction_templates` (`libero_goal` 0), 50 states from 13 initial states that `direction_templates` did not use. At each state the same robot pose, objects and fresh noise are shown under four pictures:
  as trained; **darker** (all lights at 35 %, moved to the side); **camera** (scene camera moved 10 cm and turned 5°, wrist camera unchanged); **clutter** (4 more objects on the table).
- Two tests per picture: (1) invert 14 action edits and match them to the clean-picture templates; (2) add a template to a fresh noise, execute 10 steps, and see whether the hand moves the asked way.
- Preset rule: the map "holds" if the 95 % interval of the change from the clean picture stays above −0.10 in both tests.

## Results

(50 states; intervals: paired bootstrap over the 13 episodes)

| Picture | 14 directions told apart (chance 0.07) | Change [95 %] | Template push moves the right way | Change [95 %] | pi0 alone succeeds |
|---|---:|---:|---:|---:|---:|
| as trained | 0.971 | – | 0.926 | – | 18/20 |
| darker | 0.966 | −0.006 [−0.014, +0.003] | 0.923 | −0.003 [−0.007, 0.000] | 18/20 |
| camera moved | 0.967 | −0.004 [−0.014, +0.007] | 0.926 | 0.000 [−0.004, +0.004] | 17/20 |
| 4 more objects | 0.967 | −0.004 [−0.014, +0.006] | 0.916 | −0.010 [−0.018, −0.003] | 17/20 |

- The same offset added to the actions moves the right way in 0.929 everywhere. The noise push is as large as that offset (ratio 1.01–1.02).
- Nearly all misses are the "open gripper" direction: the gripper is already open, so neither the noise nor the direct offset can show a change (0.00 for both).
- With 4 more objects, "close gripper" works a little less often (0.82 against 0.96), which gives the only interval that excludes zero.

<p><img src="../../../results/noise_action_map/scene_change/fig1_scenes.png" width="95%" alt="scene_change: the four pictures of one state"></p>

## Conclusion

The map holds under all three changes. It describes how the action expert turns noise into motion, and that hardly depends on what the picture looks like.

## Caveats

- The changes are mild for pi0: its own 10-step move shifts by 0.33–0.63 cm (another ordinary noise: about 1 cm) and its success hardly drops. A change that breaks pi0 was not tested.
- One task, one strength per change, pi0 only, simulated changes. Short pushes, not task success under steering.

Files: [summary.md](../../../results/noise_action_map/scene_change/summary.md), [scene_change/scene_change.json](../../../results/noise_action_map/scene_change/scene_change.json). Code: `experiments/noise_action_map/scene_change/`.
