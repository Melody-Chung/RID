# Position through the action, gripper through the noise

**In short.** The hybrid lifts the named object in 122 of 150 episodes, exactly as many as a plain residual that leaves the gripper to pi0. Both are above every noise-only arm (91–111).

## Run

```bash
bash experiments/mapper_vs_frs/hybrid_gripper/run.sh
```

Loads the RL checkpoints of [retarget_rl](../retarget_rl) (`run_positions.sh`).

## Question

A residual is precise, and pi0's own gripper timing is good. Is it best to steer the position through the action and the gripper through the noise? ([DESIGN.md](DESIGN.md))

## Design

- Same task as [retarget_rl](../retarget_rl): pi0 is told one object and steered to another; success = the named object lifted. libero_90 tasks 46–49, 150 episodes per arm, all arms on the same start states and noises.
- The controller is the same in every arm (offset to the known target position). The arms differ in the route of the horizontal offset (noise or action) and of the gripper command (left to pi0, noise, or action).

## Results

| Horizontal offset | Gripper | Named object lifted (n = 150) |
|---|---|---:|
| noise | left to pi0 | 107 |
| noise | noise | 104 |
| noise | action | 91 |
| noise + RL (moved-centre DSRL) | left to pi0 | 111 |
| **action** | **left to pi0** | **122** |
| action | action | 47 |
| action + RL | left to pi0 | 93 |
| **action (hybrid)** | **noise** | **122** |
| action | noise, only within reach of the object | 121 |

- Hybrid against the plain residual: 13 episodes each way, p = 1. Against the best noise arm (moved-centre DSRL): 25 / 14, p = 0.11. By the preset rule **the hybrid does not beat both**.
- Closing the gripper through the action fails (47): it closes 17 cm above the object. The noise route cannot do that, because pi0 does not close there. This is what [gripper_commands](../../gripper_commands) looks at.

<p><img src="../../../results/mapper_vs_frs/hybrid_gripper/fig_hybrid.png" width="90%" alt="Named object lifted, per arm"></p>

## Caveats

Target positions come from the simulator; one RL seed; one scene family.

Files: [summary.md](../../../results/mapper_vs_frs/hybrid_gripper/summary.md)
