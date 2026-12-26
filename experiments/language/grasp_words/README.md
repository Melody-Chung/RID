# Does “grasp it from the side” change the grasp?

**In short.** No: 0 side grasps in 240 episodes, on seen and unseen tasks, pi0 and pi0.5. Side words change the action no more than unrelated words.

## Run

```bash
bash experiments/language/grasp_words/run.sh
```

The later phases of the plan (inverting side grasps, steering between grasps) were not run: there was no second grasp to select.

## Question

Can "grasp from the top" vs "grasp from the side" be steered, on pi0-LIBERO and pi0.5-LIBERO? The plan
compared a language route (side prompt → decode → invert) with an action route (scripted side grasp → invert).
It stopped after Phase 1, because the language route never produced a side grasp.

## Design

- Tasks: `libero_90` 46 (soup can, 7.6 cm tall) and 58 (ketchup bottle, 14.5 cm); seen controls `libero_object` 0
  and 4 (the same objects in a near-identical sentence, in both models' training data).
- Phase 0, inversion check: `flow_inversion` 1a/`flow_inversion` 1b analyses on a pi0.5 run of the `direction_templates` probe (libero_goal 0, 50 states,
  14 directions), against pi0's `direction_templates` probe.
- Phase 0, scripted grasps (no policy, 10 init states): top, lateral (gripper down, slides in sideways), side
  (gripper pitched 90° or 75°). A geometric classifier labels each grasp from the tilt of the gripper at closing
  (≥ 60° = side) and the height at which the hand entered the object's footprint (≤ 3 cm = lateral).
- Phase 1, prompts: a modifier inserted after "pick up the X". Top: "from the top", "from above", "with a top-down
  grasp". Side: "from the side", "from its side", "with a side grasp". Controls: "from the blue" (nonsense),
  "carefully".
  - Open loop: the same 8 noises are decoded under every prompt at states from a scripted top approach (30–40 per
    task).
  - Closed loop: each model alone, 6 prompts × 5 seeds × 4 tasks, up to 200 steps; the first grasp is classified.

## Results

Phase 0, inversion check (FlowDAgger):

| | pi0 (reference) | pi0.5 |
|---|---:|---:|
| Action → noise → action, difference rate: own chunk / edited chunks | 1.18 % / 1.06 % | **0.74 % / 0.83 %** |
| Hand displacement relative to executing the edit directly | 0.999 | 0.994 |
| Noise → action → noise, noise MSE (2 = an unrelated sample) | 2.20 | 2.27 |
| `direction_templates`: the 14 directions told apart from the noise (held out, chance 7.1 %) | 96.1 % | 96.6 % |
| `direction_templates`: x / y / z read straight off noise dims 0–2 (R²) | 0.96–0.98 | 0.95–0.97 |

Phase 0, scripted grasps (lifted out of 10; the classifier labelled every lift with the scripted mode):

| Task | top | lateral | side 90° | side 75° |
|---|---:|---:|---:|---:|
| 46 soup can | 10 | 10 | 2 | 5 |
| 58 ketchup | 10 | 10 | 10 | 10 |

On the can, a sideways hand stalls about 9 cm above the table, so the true side grasp only works on the ketchup.

Phase 1 (sensitivity = how much the chunk changes when only the prompt changes, divided by how much it changes
between two noises under the base prompt; first 10 rows):

| | pi0.5 | pi0 |
|---|---:|---:|
| Episodes with a side or tilted grasp, any prompt | **0 / 120** | **0 / 120** |
| Gripper tilt at closing (median per task and prompt) | 1–6° | 1–6° |
| Open loop: side minus top prompts, change in tilt over the chunk | −0.14 to +0.09° | −0.66 to +0.07° |
| The policy's own noise: tilt change over the chunk (99th percentile) | 14–28° | 17–27° |
| Sensitivity, side prompts | 0.25–0.37 | 0.56–0.86 |
| Sensitivity, "from the blue" | 0.23–0.44 | 0.50–0.65 |

- The seen libero_object tasks look the same: 5/5 top grasps under every prompt, for both models.
- pi0 on task 46: with the base prompt it reaches for the tomato sauce and lifts nothing (0/5); with any modifier,
  "from the blue" included, it lifts the soup with a top grasp (3–5/5). The words change which object pi0 picks,
  not how it grasps (5 episodes per prompt).
- Task 58: both models lift the alphabet soup instead of the ketchup (pi0.5 28/30, pi0 23/30), as in `prompt_steering` D.

## Conclusion

- Neither pi0 nor pi0.5 takes a grasp-mode instruction, even on tasks they were trained on. Side words change the
  actions no more than a nonsense phrase.
- pi0.5-LIBERO inverts at least as accurately as pi0 and has the same "noise dim d ≈ action dim d" structure (`direction_templates`).
- Phases 2–5 (invert scripted side grasps, compare with the `direction_templates` / `primitives` / `prompt_steering` directions, transfer without inversion)
  were not run. With no side chunk from language there is nothing to compare against. `prompt_steering` B and `jacobian` already
  predict the action route: a side grasp lies far outside both models' samples, so its inverted noise would be
  atypical and would amount to a rotation offset written in noise coordinates.
- Caveats: 5 episodes per cell; the open-loop states all come from a scripted top approach; the grasp labels are
  geometric.

Files: [design](DESIGN.md); inversion check
[pi0.5 1a](../../../results/noise_action_map/flow_inversion/pi05_vs_pi0/pi05_1a/summary.md), [pi0.5 1b](../../../results/noise_action_map/flow_inversion/pi05_vs_pi0/pi05_1b/summary.md),
[pi0 1a](../../../results/noise_action_map/flow_inversion/pi05_vs_pi0/pi0_1a/summary.md), [pi0 1b](../../../results/noise_action_map/flow_inversion/pi05_vs_pi0/pi0_1b/summary.md);
[pi0.5 `direction_templates` projections](../../../results/noise_action_map/direction_templates/elements_pi05/project_all/summary.md);
[scripted grasps](../../../results/language/grasp_words/phase0/feasibility/summary.md); [Phase 1 report](../../../results/language/grasp_words/phase1/report/summary.md).
Raw data and GIFs are local in `runs/language/grasp_words/`.
