# `grasp_words`: grasp mode (top vs side) in noise space

**Question.** Is "grasp from the top" vs "grasp from the side" a direction in the noise space of a frozen
flow-matching VLA, the way single-DOF edits are (`direction_templates`)? Does the same mode look the same when it comes from
**language** (prompt "... from the side", decode, invert) and from an **action** (scripted side grasp, invert)?
How does it relate to the element templates (`direction_templates`/`direction_templates` (composites)), the primitive directions (`primitives`) and the language
results (`prompt_steering`)? Run on pi0-LIBERO (H=50) and pi0.5-LIBERO (H=10).

## Setup

| Item | Setting |
|---|---|
| Policies | pi0-LIBERO (`.local/models/pi0-libero`, H=50) and pi0.5-LIBERO (`.local/models/pi05-libero`, H=10); 10 Euler steps; FlowDAgger inversion |
| Main suite | `libero_90` 46 "pick up the alphabet soup and put it in the basket", 58 "pick up the ketchup and put it in the tray" (unseen by both policies; same scenes as `vlm_planner`, `primitives`, `prompt_steering`, `jacobian`) |
| Seen control (Phase 1 only) | `libero_object` 0 "pick up the alphabet soup and place it in the basket", 4 "... ketchup ..." (same objects, near-identical sentence, in the training data) |
| Execution | 8 executed steps per re-plan for both models |

## Grasp modes and how they are measured

| Mode | Orientation | Approach |
|---|---|---|
| top | gripper pointing down | hover above the object, descend vertically |
| lateral (done first) | gripper pointing down | descend beside the object to grasp height, slide in horizontally (object passes between the open fingers) |
| side | gripper pitched ~90° about its finger axis (fingers horizontal) | rotate at a safe height, descend beside the object, approach horizontally at mid-height |
| side75 | as side, pitched 75° | for short objects (see below) |

Approach direction (lateral and side), relative to the robot base: `tan+` / `tan-` (from the side of the
radial line), `back` (from the far side, pointing toward the base), `radial` (pointing away from the base);
the first one with >= 5 cm clearance from other objects and a pre-grasp point 30-72 cm from the base is used.
Smoke-test findings (seed 100) that set this order:
- radial fails for any pitch >= 60°: robot0_joint6 sits at its lower limit;
- a pre-grasp point 23 cm from the base puts robot0_joint4 at its limit (task 58 ketchup, radial);
- `tan+` reaches every waypoint on task 58 (ketchup, 14.5 cm tall) at 90° and 75°;
- on task 46 (soup can, 7.6 cm tall) a horizontal hand stalls ~9 cm above the table (no joint limit, likely
  the wrist on the table), above the can's top; pitched 75° it grasps the upper part and lifts the can.

Classifier (offline, from the recorded per-step end-effector trajectory and object positions), at the first
close command near an object:
- **tilt** = angle between the gripper's approach axis and world down (axis calibrated at reset, where the
  gripper points down): >= 60° side, 30-60° oblique, < 30° top-down family;
- **entry height** (top-down family): hand height above the final grasp height when it last entered the
  object's footprint (radius + 2 cm). <= 3 cm lateral, otherwise top.
- Raw tilt / entry height are stored so thresholds can be revisited. Phase 0c checks the classifier on scripted
  grasps of known mode.

## Phases

### Phase 0: gates
- **0a/0b** pi0.5 `direction_templates` probe (`libero_goal` 0, 50 states, 14 element directions x alpha 0.25/0.5, direct +
  FlowDAgger), identical to pi0's `direction_templates`. Gives the pi0.5 element templates (needed in Phase 3) and, via
  the `flow_inversion` analysis (1a, 1b) on both models' `direction_templates` probes, the inversion gate: pi0 reached a 1.18% difference rate and
  0.999 of direct. **Pass:** pi0.5 within ~2x of pi0 on difference rate, displacement / direct > 0.95.
- **0c** physical feasibility, no policy: scripted top / lateral / side grasps (pure P-controller on the
  end-effector pose, OSC delta actions) on `libero_90` 46/58, 10 init states each. Lift success, object pushed
  before closing, classifier label vs the scripted mode. **Pass:** lateral and side lift the target in most
  states and the classifier recovers the scripted mode.

### Phase 1: does the prompt change the grasp? (decode only)
Prompts per task, built from the task sentence by inserting a modifier after "pick up the X":
base; top: "from the top", "from above", "with a top-down grasp"; side: "from the side", "from its side",
"with a side grasp"; controls: "from the blue" (nonsense), "carefully" (meaningful, irrelevant).
- **Open loop.** States from the scripted top approach (identical for both models and all prompts), every 8 steps
  until the gripper closes. At every state the same K noises are decoded under every prompt. Measured on the
  first min(H, 10) rows: prompt sensitivity = mean |A_p(z) - A_base(z)| / mean |A_base(z) - A_base(z')|
  (prompt effect relative to the noise-induced spread; ~0 = prompt ignored), and paired differences of
  mode-relevant features (pitch/roll rotation, horizontal vs vertical motion, gripper) for side vs top prompts.
  Observations and noises are stored so Phase 3 can invert the chunks (`prompt_steering` A: dz = inv_A(B) - inv_A(A)).
- **Closed loop.** The policy alone with each prompt (base, "from the top", the three side phrasings, "from
  the blue"), 5 init states, until an object is lifted > 5 cm or 200 steps. Grasp-mode label of the first
  grasp, which object was lifted. Every re-plan also decodes 7 extra noises at the policy's own state (natural
  rate of each mode under ordinary noise, `primitives` style).
- Expected: pi0 ignores the modifier (`prompt_steering` C: direction words retention 0.00; `prompt_steering` D: nouns weakly followed);
  pi0.5 is the open question. The libero_object pair separates "words ignored" from "unseen task".

### Later phases (not run)
Stopped after Phase 1 (2026-12-13): no prompt produced a side grasp in either model (0/240 episodes), so the
language route has nothing to invert and `prompt_steering` B/`jacobian` already predict the action route. Results:
[README](README.md).

- **Phase 2** action -> noise: scripted top / lateral / side chunks inverted under the base prompt and under the
  side prompt; dz_mode = inv(a_side) - inv(a_top); reconstruction and typicality (`flow_inversion` 1a, `prompt_steering` C).
- **Phase 3** comparison: dz_mode vs `direction_templates` element templates (least squares, R²), `direction_templates` (composites) additivity, `chunk_horizon` 5a
  segments (rotate, then approach), `row_profile` constant push, `primitives` primitive directions, `prompt_steering` A language noise.
- **Phase 4** transfer without inversion (`template_transfer`/`template_transfer` (closed loop) style, closed loop): baseline, prompt, direct, inv, transfer,
  naive, shuffled, random.
- **Phase 5** pi0 vs pi0.5 on all of the above.

## Files

```
grasp.py          scripted top / lateral / side grasps (no policy), geometry, grasp-mode classifier
feasibility.py    Phase 0c
prompt_test.py    Phase 1 (open + closed loop), raw data per task
analyze_prompt.py Phase 1 report (CPU; re-classifies from raw data)
run.sh            0a/0b (pi0.5 `direction_templates` probe + `flow_inversion` 1a/`flow_inversion` 1b analyses) and 0c
                  then Phase 1 for both models
```
Outputs go to `runs/language/grasp_words/`.
