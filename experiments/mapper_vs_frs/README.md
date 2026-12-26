# Noise mapper, flow reversal steering and residuals

Flow Reversal Steering (FRS, arXiv 2606.13675) edits an action and runs the flow backward to find its noise. Because every noise dimension already moves its own action dimension, a mapper without the backward pass does as well.
So does the control that the FRS and DSBC papers, as far as we found, leave out: the same offset, shrunk to the same strength, added to the action.

## Experiments

| Experiment | Question | Answer |
|---|---|---|
| [`frs_vs_residual`](frs_vs_residual) | Flow reversal steering against a shrunk residual and the noise mapper | With the same direction commands on 12 tasks (n = 120), FRS (0.40), a residual shrunk to the same strength (0.36) and the noise mapper without any inversion (0.43) are not told apart. Trained on the same demonstrations, a residual policy does at least as well as a noise policy. |
| [`retarget_rl`](retarget_rl) | Making pi0 grasp another object: moved noise centre, FRS and DSRL | Moving the noise centre toward the target is what works. With direction commands the mapper alone lifts the named object in **27 of 30** episodes and the paper's FRS in 26; plain DSRL reaches 12, and DSRL on top of either centre adds nothing (25 and 25). When pi0 finishes the task after the lift, the object ends in the basket in 22 (mapper), 20 (residual) and 19 (FRS) of 30; with our steering kept on it is 13, 13 and 19. |
| [`hybrid_gripper`](hybrid_gripper) | Position through the action, gripper through the noise | The hybrid lifts the named object in 122 of 150 episodes, exactly as many as a plain residual that leaves the gripper to pi0. Both are above every noise-only arm (91–111). |
| [`direction_only`](direction_only) | One direction per episode, without distance or controller | Too little information for any route: the best arm (noise centre at a quarter of the strength) lifts the named object in 17 of 90 episodes, the best residual in 11, and RL does not learn. |

## What the experiments say together

| Setting | Policy alone | FRS (paper's setting) | Noise mapper | Residual, no learning | Experiment |
|---|---:|---:|---:|---:|---|
| Direction commands, 12 tasks of LIBERO-90, pi0.5, n = 120 | 0.03 | 0.35 | **0.43** | 0.36 | [frs_vs_residual](frs_vs_residual) |
| Lift an object the prompt does not name, direction commands, pi0, n = 30 | 3 | 26 | **27** | 23 | [retarget_rl](retarget_rl) |
| … and into the basket, pi0 on its own after the lift, n = 30 | 1 | 19 | **22** | 20 | [retarget_rl](retarget_rl) |
| … and into the basket, steering kept on (the planned main setting), n = 30 | 1 | **19** | 13 | 13 | [retarget_rl](retarget_rl) |

None of the differences between the three steered columns is significant (mapper against FRS: p = 0.10 on the 12 tasks, p = 0.11 in the last row).

- **Reinforcement learning in the noise (DSRL)** reaches 12 of 30 from ordinary noise. From a centre moved by FRS or by the mapper it reaches 25 of 30, no better than the centre alone ([retarget_rl](retarget_rl)).
- **Leave the gripper to the policy.** An offset for the hand with pi0's own gripper lifts 122 of 150; so does an offset for the hand with the gripper pushed through the noise ([hybrid_gripper](hybrid_gripper)).
- **Without a target position or distance nothing works well**: at best 17 of 90 ([direction_only](direction_only)).
- **Learning from steered episodes**: a residual policy does at least as well as a noise policy (DSBC), and better from moved start states ([frs_vs_residual](frs_vs_residual)).
