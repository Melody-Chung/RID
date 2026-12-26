# `scripted_command`: A gripper-only command, through the noise or as a residual (closed loop, pi0-LIBERO)

## Question
`decision_points` (open loop, one step): at grasp / no-grasp decision points a small push on the gripper noise switches pi0 to its
own other action (0.85, on pi0's distribution), while setting the gripper command (a residual) changes only the gripper
and leaves the arm in the old mode (0.46). If that holds in closed loop, a planner that only says **"grasp now" /
"release now" / "do not grasp"**, without positions, gets pi0's whole grasp / release skill through the noise, while the
same command as a residual closes or opens the gripper at the wrong place.

Prediction: with the hand already at grasp height both work; the higher the hand starts, the more the residual fails
(closes in the air / drops from high) while the noise keeps working as long as pi0's grasp mode includes the descent.

## Scenarios (start states built by the `grasp_words` scripted P-controller, snapshotted; every arm starts from the same state)
| | start state | command | success within 48 steps |
|---|---|---|---|
| A grasp | hand above the task object, 2 / 5 / 10 cm above its origin, horizontal offset 0 / 1.5 cm, gripper open | close | object lifted ≥ 3 cm and within 6 cm of the hand at the end |
| B release | object held (scripted grasp), hand above the container at 16 / 24 / 32 cm (16 = `vlm_planner` oracle release height), offset 0 / 2 cm | open | task success (object in the container) at any step |
| C do not grasp | hand above another (distractor) object, 2 / 5 cm, offset 0 / 1.5 cm, gripper open | open | distractor never lifted ≥ 2 cm and displaced < 2 cm at the end |

libero_90 tasks 46 and 58, seeds 100–109: 2 × 10 × 16 start states (setup failures, e.g. a scripted grasp that drops the
object, are logged and excluded).

## Arms (the command is applied at every 8-step chunk, as a latched planner command)
| arm | |
|---|---|
| `pi0` | no command |
| `noise_grip` | noise dim 6 (gripper) + sign × 0.35 × the `direction_templates` grip template on every row (`decision_points`'s best strength) |
| `resid_grip` | gripper action set to +1 (close) / −1 (open) |
| `noise_rand` | a fresh random push with the same norm, noise dims 0–6 (control) |
| `resid_script` | upper bound that needs geometry: residual P-controller (`vlm_planner` oracle) to the right height, then the gripper command (A: object + 1 cm, close, lift 10 cm; B: container + 16 cm, open; C: up 10 cm, open) |
| `best8` | 8 samples per chunk, keep the first whose 8-step mean gripper action has the commanded sign (8× decoding) |

## Metrics
Success; step of the gripper change; A: target object displacement before the grasp (knocked), closes on nothing;
B: object–container horizontal distance at the end; C: distractor displacement; noise |z|²/n.

## Decision rule
- **Noise gives pi0's skill for free** if `noise_grip` ≥ `resid_grip` + 20 points at the two higher start heights of A or
  B (pooled over tasks and offsets), with `noise_rand` clearly lower; the closer to `resid_script`, the less geometry the
  planner needs.
- **No closed-loop benefit** if the arms are within 10 points at every height: `decision_points`'s advantage was one step only.
- C is reported separately (a residual "open" cannot knock less than the noise unless pi0 also stops descending).

## Caveats
Scripted start states (pi0 did not drive there); 48-step window; the gripper template strength is fixed at `decision_points`'s
best; two tasks.
