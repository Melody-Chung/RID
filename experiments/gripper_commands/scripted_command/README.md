# A gripper command given too early

**In short.** Commanded from 10 cm above the object, the noise route grasps in 0.70 of the cases and a gripper residual in 0.33, because pi0 closes only when it is there. At 2–5 cm the residual is better.

## Run

```bash
bash experiments/gripper_commands/scripted_command/run.sh
```

## Question

`decision_points` found (open loop, one step) that at grasp / no-grasp decisions a small push on the gripper noise
switches pi0 to its own other action (0.85), while setting the gripper command leaves the arm in the old mode (0.46).
In closed loop, does a planner that only says **"grasp now", "release now" or "do not grasp"**, without positions, get
pi0's whole grasp / release through the noise, while the same command as a residual closes or opens at the wrong place?
Prediction: the higher the hand starts, the more the residual fails, while the noise keeps working as long as pi0's
grasp includes the descent.

## Design

([DESIGN](DESIGN.md); pi0-LIBERO, closed loop)
- Start states built by a scripted controller and snapshotted, so every arm starts from the same state:
  - **A, grasp now**: hand above the task object at 2 / 5 / 10 cm, horizontal offset 0 or 1.5 cm, gripper open.
    Success = object lifted ≥ 3 cm and within 6 cm of the hand after 48 steps.
  - **B, release now**: object held, hand above the container at 16 / 24 / 32 cm (16 = `vlm_planner`'s release height),
    offset 0 or 2 cm. Success = task success within 48 steps.
  - **C, do not grasp**: hand above a distractor object at 2 / 5 cm, gripper open. Success = the distractor is never
    lifted ≥ 2 cm and moves < 2 cm.
- libero_90 tasks 46 and 58, seeds 100–109: 1920 runs. All 60 task-58 release start states failed in setup (the
  scripted grasp dropped the ketchup), so B is task 46 only.
- Arms (the command is repeated at every 8-step chunk, as a planner would latch it):
  - **pi0 alone**;
  - **noise, gripper template**: noise dim 6 pushed by 0.35 × the `direction_templates` grip template on every row (`decision_points`'s best
    strength);
  - **residual, gripper command**: the gripper action set to +1 (close) or −1 (open);
  - **noise, random push**: a fresh random push of the same norm on noise dims 0–6 (control);
  - **residual + scripted height**: meant as the upper bound that needs geometry, a P-controller to the right height,
    then the gripper command;
  - **best of 8**: 8 samples per chunk, keep the first whose mean gripper action has the commanded sign.
- Decision rule: the noise is useful if it beats the gripper residual by ≥ 20 points at the two higher start heights of
  A or B.

## Results

(success rate; A and C pool both tasks, 40 runs per height; B is task 46, 20 per height)

| Scenario, start height | pi0 alone | Noise, gripper template | Residual, gripper command | Noise, random push | Residual + scripted height | Best of 8 |
|---|---:|---:|---:|---:|---:|---:|
| A grasp, 2 cm | 0.45 | 0.53 | **0.75** | 0.45 | 0.40 | 0.45 |
| A grasp, 5 cm | 0.50 | 0.68 | **0.88** | 0.42 | 0.45 | 0.45 |
| A grasp, 10 cm | 0.53 | **0.70** | 0.33 | 0.53 | 0.47 | 0.68 |
| A grasp, all (120) | 0.49 | 0.63 | 0.65 | 0.47 | 0.44 | 0.53 |
| B release, all (60) | 0.97 | 1.00 | 1.00 | 0.93 | 1.00 | 0.95 |
| C do not grasp, 2 cm | 0.05 | 0.15 | 0.78 | 0.03 | **0.90** | 0.03 |
| C do not grasp, 5 cm | 0.20 | 0.33 | 0.78 | 0.28 | **1.00** | 0.25 |
| C do not grasp, all (80) | 0.12 | 0.24 | 0.78 | 0.15 | **0.95** | 0.14 |

- **The predicted crossover appears**: with height the gripper residual falls (0.75 → 0.88 → 0.33) and the noise rises
  (0.53 → 0.68 → 0.70). From 10 cm the residual closes in the air on every task-46 start (0/20; the object is not lifted).
- **By task**: on task 46 pi0 already grasps by itself (0.83), and the noise adds nothing (0.85). The noise's gain is on
  task 58 (pi0 0.15 → 0.42), where the gripper residual does better still (0.80).
- **The direction matters**: a random push of the same norm does what pi0 alone does (A 0.47, C 0.15).
- **Decision rule** (two higher start heights): A noise 0.69 vs residual 0.60 (+9 points, +20 required); B 1.00 vs 1.00.
  **No closed-loop benefit.**
- **Do not grasp**: the noise cannot stop pi0 from grasping a distractor (0.24, pi0 0.12); setting the gripper open does
  (0.78).
- The template push is not typical: |z|²/n 1.20 (prior 1 ± 0.076). `decision_points`'s smallest effective push (1.01) is weaker
  than the template strength used here.

<p><img src="../../../results/gripper_commands/scripted_command/fig_success.png" width="100%" alt="scripted_command success by start height"></p>

*Success against start height for each scenario and arm.*

## Conclusion

- `decision_points`'s advantage survives in closed loop **only where the residual fails by construction**: a "close" sent from
  10 cm above the object (0.70 vs 0.33). At grasp height, and for "do not grasp", the plain gripper command is better.
- A planner still has to know whether the hand is low enough to grasp. The noise relieves it of that only within a
  band of start heights, and it cannot veto a grasp pi0 has decided on.
- Release is no test: pi0 opens above the basket by itself (0.97).

## Caveats

- "Residual + scripted height" is broken on task 58, so it is not an upper bound there: it descends to the object's
  origin + 1 cm, which is inside the ketchup bottle. The hand stops about 5 cm away and the close is almost never sent
  (task 58, A: 0.00; task 46: 0.88).
- Scripted start states (pi0 did not drive there); a 48-step window; one template strength; B only on task 46.

Files: [summary.md](../../../results/gripper_commands/scripted_command/summary.md), [summary.json](../../../results/gripper_commands/scripted_command/summary.json). Code:
`experiments/gripper_commands/scripted_command/` (`run_grip.py`, `analyze.py`, `run.sh`).
