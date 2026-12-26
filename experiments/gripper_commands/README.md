# Gripper and timing: when is the noise the better place?

A residual closes the gripper now, wherever the hand is. A noise push asks the policy for its own grasp, and the policy goes down first. This makes the noise more forgiving when “close” comes too early, and worse when the timing is right.

## Experiments

| Experiment | Question | Answer |
|---|---|---|
| [`decision_points`](decision_points) | A small noise push at pi0's decision points | For the gripper decision a push of the noise works better than a residual (0.85 against 0.46). For motion decisions the residual works better (0.92 against 0.73–0.85). |
| [`scripted_command`](scripted_command) | A gripper command given too early | Commanded from 10 cm above the object, the noise route grasps in 0.70 of the cases and a gripper residual in 0.33, because pi0 closes only when it is there. At 2–5 cm the residual is better. |
| [`vlm_command`](vlm_command) | A live VLM gives the gripper command | With a strong VLM there is no difference between the routes. With a weak VLM that calls too early the noise has a small advantage (0.57 against 0.48 on 96 new starts, p = 0.049, from one of the two objects). |
| [`go_or_hold`](go_or_hold) | Go now or hold? | No advantage for the noise in the offline test. The closed-loop part was not run: in the substitute scene pi0.5-DROID never reached the object (0 of 10). |

## What the experiments say together

| “Close” is sent … | Through the noise | Added to the action | Experiment |
|---|---:|---:|---|
| 10 cm above the object, script (n = 40) | **0.70** | 0.33 | [scripted_command](scripted_command) |
| 2–5 cm above the object, script (n = 80) | 0.60 | **0.81** | [scripted_command](scripted_command) |
| by a strong live VLM | no difference shown | | [vlm_command](vlm_command) |
| once, by a weak VLM that calls too early (n = 96, new starts) | **0.57** | 0.48 | [vlm_command](vlm_command) |

- The last row is the only confirmed win of the noise in closed loop (p = 0.049). It comes from one of two objects, and it is undecided against a residual that is made to choose a time (0.50, p = 0.12).
- Open-loop tests overstate the noise: at pi0's decision points it wins on the gripper (0.85 against 0.46, [decision_points](decision_points)), but in closed loop at normal heights the residual wins.
- The noise cannot stop a grasp the policy has decided on (0.24 against 0.78 for the residual, [scripted_command](scripted_command)).
- [go_or_hold](go_or_hold) could not be tested in closed loop: pi0.5-DROID does not reach the object in the substitute scene.
