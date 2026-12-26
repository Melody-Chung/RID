# A live VLM gives the gripper command

**In short.** With a strong VLM there is no difference between the routes. With a weak VLM that calls too early the noise has a small advantage (0.57 against 0.48 on 96 new starts, p = 0.049, from one of the two objects).

## Run

```bash
bash experiments/gripper_commands/vlm_command/run.sh every_chunk
bash experiments/gripper_commands/vlm_command/run.sh once
bash experiments/gripper_commands/vlm_command/run.sh once_weak
bash experiments/gripper_commands/vlm_command/run.sh once_weak_confirm
```

The live planner needs a VLM login ([docs/INSTALL.md](../../../docs/INSTALL.md)); model names are arguments. The time-limit part of the first plan (`run_speed`) was dropped after calibration.

## Question

A vision-language model (VLM) may only say "close", "open" or "leave the gripper to the policy". Is the noise at least as good a route for this
command as setting the gripper action (the residual)? `scripted_command` (scripted commands) found that the noise wins only when `close` comes too early. Does a live VLM make that mistake?

## Design

([DESIGN](DESIGN.md), [ONCE](DESIGN_once.md), [ONCE_WEAK](DESIGN_once_weak.md),
[ONCE_WEAK_CONFIRM](DESIGN_once_weak_confirm.md); pi0-LIBERO, closed loop)
- **Task**: grasp and lift within 64 steps (3.2 s). The hand starts right above the soup can (libero_90 task 46) or the ketchup (task 58), gripper open. pi0 moves the arm in every arm.
  Success = the object is ≥ 3 cm above its start and within 6 cm of the hand at step 64.
- **Two routes for the same command**: noise = ±0.35 × the `direction_templates` gripper template on noise dim 6 (|z|²/n ≈ 1.2, ordinary noise 1); residual = the gripper action set to ±1.
  The prompt is the same for both, except one paragraph that says truthfully what the command does on that route.
- **What the VLM sees**: `positions` = two camera images plus the hand and object positions; `images only` = the images.
- **Four parts**, each with its rule fixed before the run:

| Part | VLM | Calls | Starts per arm |
|---|---|---|---|
| Every chunk | Astra (gpt-6.3-astra, medium) | before every 8-step chunk | 64 (hand 2, 5, 10, 15 cm above) |
| Once | Astra | one, at step 0: command **and** the step at which it begins | 72 (5, 10, 15 cm; new seeds) |
| Once, weak | gpt-5.6-luna, effort low (the only weak model tried) | the same single call | the same 72 |
| Confirmation | the same weak model, positions only | the same single call | 96 new ones (10, 15 cm; initial states no gripper experiment had used) |

- **Rules**: Every chunk: "noise ≥ residual" if the 95 % interval of the paired difference stays above −0.10. Once and Once-weak: "noise > residual" if, on the 48 far starts (10–15 cm), the interval
  is above 0 and the Holm-corrected McNemar p < 0.05. Confirmation: the same test on the 96 new starts, then noise against a residual whose prompt does not offer "leave it to pi0".
- The planned speed part was dropped before its main run, so speed is **not tested**.

## Results, a call before every chunk

(Astra every chunk, n = 64; pi0 alone 0.50)

| Astra sees | noise | residual | difference [95 %] | verdict |
|---|---:|---:|---|---|
| positions | 0.64 | 0.69 | −0.05 [−0.12, +0.03] | "noise ≥ residual" not supported |
| images only | 0.66 | 0.70 | −0.05 [−0.11, +0.00] | "noise ≥ residual" not supported |

## Results, one call per grasp

Far starts (hand 10–15 cm above the object, n = 48; pi0 alone 0.46)

| Commander | noise | residual | difference [95 %] | only noise / only residual | p (Holm) | verdict |
|---|---:|---:|---|---:|---:|---|
| Astra, positions | 0.67 | 0.58 | +0.08 [−0.08, +0.27] | 9 / 5 | 0.85 | no difference shown |
| Astra, images only | 0.67 | 0.62 | +0.04 [−0.12, +0.21] | 7 / 5 | 0.85 | no difference shown |
| **weak GPT, positions** | **0.67** | 0.48 | +0.19 [+0.04, +0.33] | 11 / 2 | **0.045** | **noise > residual** |
| weak GPT, images only | 0.67 | 0.54 | +0.12 [−0.04, +0.31] | 10 / 4 | 0.18 | no difference shown |
| no VLM: `close` at step 0 | 0.67 | 0.17 | +0.50 [+0.29, +0.69] | 26 / 2 | < 0.001 (secondary, not corrected) | – |

- **All five noise rows have the same outcome at every start as the fixed script "close at step 0".** On the noise route the weak model answered exactly that 72 of 72 times with either information; Astra did so 71 of
  72 times with images only and 58 of 72 with positions (otherwise steps 4–12). So the VLM adds nothing there; the noise does not need one for this command.
- **The weak model does not close too early on the residual route.** It begins at step 24 (positions, median) with the hand 3.9 cm above the object; Astra also step 24, 4.0 cm.
  What it does is **leave the gripper to pi0** ("the policy should control the timing"): 29 of 72 answers with positions, 19 of 72 with images only. Astra never does this.

Split of the far starts by the weak model's answer on the residual route (post hoc, not in the rule; [decompose.md](../../../results/gripper_commands/vlm_command/once_weak/decompose.md)):

| Information | Answer | n | noise | residual | pi0 alone | only noise / only residual |
|---|---|---:|---:|---:|---:|---:|
| positions | leave it to pi0 | 24 | 0.67 | 0.33 | 0.33 | 8 / 0 |
| positions | close, with a delay | 24 | 0.67 | 0.62 | 0.58 | 3 / 2 |
| images only | leave it to pi0 | 16 | 0.75 | 0.56 | 0.56 | 3 / 0 |
| images only | close, with a delay | 32 | 0.62 | 0.53 | 0.41 | 7 / 4 |

- With positions, 8 of the 9 net episodes come from the starts where the weak model gave no command. Where it did give one, the two routes are about equal. **The new starts below do not repeat this pattern.**
- By object (far starts, weak, positions): ketchup 0.46 vs 0.17, soup 0.88 vs 0.79. pi0 alone already lifts the soup (0.83) and rarely the ketchup (0.08).
- The weak model's residual is no better than pi0 alone from far (0.48 vs 0.46); the noise is (0.67 vs 0.46, 11 / 1, p = 0.006).

<p><img src="../../../results/gripper_commands/vlm_command/once_weak/fig_weak.png" width="90%" alt="vlm_command: one gripper command per grasp, noise against residual, by commander"></p>

*Far starts, n = 48 per bar, Wilson 95 % intervals. The dashed line is pi0 alone.*

## Results, confirmation on new starts

(weak GPT, positions, 96 new starts, hand 10–15 cm above the object; 288 calls, none failed)

| Arm | all | soup (n = 48) | ketchup (n = 48) | noise − this arm [95 %] | only noise / only this arm | p |
|---|---:|---:|---:|---|---:|---:|
| **weak GPT, noise** | **0.57** | 0.85 | 0.29 | – | – | – |
| weak GPT, residual | 0.48 | 0.85 | 0.10 | **+0.09 [+0.02, +0.18]** | 13 / 4 | **0.049** |
| weak GPT, residual, must choose a time | 0.50 | 0.85 | 0.15 | +0.07 [−0.01, +0.16] | 11 / 4 | 0.12 |
| no VLM: residual `close` from step 24 | 0.52 | 0.85 | 0.19 | +0.05 [−0.03, +0.14] | 11 / 6 | 0.33 |
| pi0 alone | 0.48 | 0.85 | 0.10 | +0.09 [+0.01, +0.18] | 12 / 3 | 0.035 |

- **Test 1, noise > residual: confirmed by the rule, but only just.** The difference is half the first estimate (+0.09 against +0.19). One episode going the other way would give p = 0.08–0.10, and counting each
  scene once (two heights per scene) gives 11 / 3, p = 0.057.
- **Test 2, noise against a residual that must choose a time: undecided.** The interval includes 0, and a gap of 0.10 is not excluded.
- **Everything comes from the ketchup, mostly from 10 cm** (11 of 24 with the noise, 3–5 of 24 with the residuals, 4 of 24 pi0 alone). On the soup all five arms, pi0 alone included, have the same outcome at every start,
  so those 48 starts say nothing about the command.
- **"The weak model declines" does not explain the gap here.** It left the gripper to pi0 at 42 of 96 starts, but the gap is the same there (0.55 vs 0.45) as where it gave a command (0.59 vs 0.50), and forcing a
  time adds only 0.02.
- The noise arm is again the script "close at step 0" at all 96 starts.
- Post hoc, not in the rule ([check.md](../../../results/gripper_commands/vlm_command/once_weak_confirm/check.md)): the noise lifts the object ≥ 3 cm at some time more often (65 of 96, against 52, 53 and 52 for the three residuals; p = 0.011, 0.008, 0.004), but
  loses more of these grasps by step 64 (10 against 6, 5 and 2). In 6 of the 10, pi0 had opened the gripper again although `close` was still in force; with the residual that cannot happen.

<p><img src="../../../results/gripper_commands/vlm_command/once_weak_confirm/fig_confirm.png" width="90%" alt="vlm_command-confirm: success on 96 new starts, and the noise minus each residual"></p>

*Left: success, n = 96 per bar, Wilson 95 % intervals. Right: paired difference, bootstrap 95 % intervals.*

## Conclusion

- **With a strong VLM the two routes do not differ**: Astra waits until the hand is down, which removes the residual's weak spot.
- **With a weak VLM and positions the noise has a small advantage over the residual that this VLM times itself** (+0.09 on new starts, on one of two objects). With images only it is not shown. An advantage over
  the residual in general is not shown either: a residual that must choose a time, or a fixed "close from step 24" without any VLM, comes within 0.05–0.07 and is not separated from the noise.
- What holds in every part: "close now" through the noise works without choosing a moment, because pi0 still picks it. The residual needs one roughly right number (0.17 when it closes at step 0, on the earlier starts; 0.52 from step 24, on the new ones).
- Not supported: "the noise tolerates a VLM's timing errors". The weak model times its `close` like Astra; only the scripted early `close` shows the effect (0.67 vs 0.17).
- The likely trade-off (post hoc): the noise starts more grasps, the residual keeps the fingers shut.

## Caveats

- Both weak-VLM tests with positions are just below the line (p = 0.045 and 0.049). The first used starts that had been used before; the second used new ones.
- One weak model. All of the confirmed difference comes from one object, the ketchup bottle.
- The noise route was never asked to *refuse* a grasp here. In `scripted_command` it could not stop pi0 grasping a distractor (0.24 vs 0.78).
- Two objects, scripted start states, no horizontal offset. The simulator waits during the call, so the latency is not simulated.

Files: [vlm_command/every_chunk/summary.md](../../../results/gripper_commands/vlm_command/every_chunk/summary.md), [vlm_command/once/summary.md](../../../results/gripper_commands/vlm_command/once/summary.md), [vlm_command/once_weak/summary.md](../../../results/gripper_commands/vlm_command/once_weak/summary.md),
[vlm_command/once_weak_confirm/summary.md](../../../results/gripper_commands/vlm_command/once_weak_confirm/summary.md), [check.md](../../../results/gripper_commands/vlm_command/once_weak_confirm/check.md). Code: `experiments/gripper_commands/vlm_command/`.
