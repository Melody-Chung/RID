# Go now or hold?

**In short.** No advantage for the noise in the offline test. The closed-loop part was not run: in the substitute scene pi0.5-DROID never reached the object (0 of 10).

## Run

```bash
bash experiments/gripper_commands/go_or_hold/run.sh offline
bash experiments/gripper_commands/go_or_hold/run.sh gate
```

The live planner needs a VLM login ([docs/INSTALL.md](../../../docs/INSTALL.md)); model names are arguments.

## Question

At some states pi0.5-DROID's samples split into "go" and "hold" (35 of 184 droid_100 frames). There a command could be one bit, and the policy would supply direction, distance and
gripper. Is a VLM's one-bit call through the noise more accurate than a correction in cm added to the action?

## Design

([DESIGN](DESIGN.md); written before any call)
- **Part A, offline**: the 35 go / hold states (22 episodes), Astra, one call per state and interface. Error = distance to the logged human's displacement over the next 8 steps.
- **Part B, closed loop**: pi0.5-DROID in a LIBERO scene rebuilt to look like DROID (no DROID simulator runs on this machine). A gate first: hand within 5 cm of the object in ≥ 5 of 10
  episodes and a lift in ≥ 2 of 10.

## Results, part A

(35 states)

| Command | Error, mean (cm) | Same side as the human (go / hold) |
|---|---:|---:|
| policy alone | 4.13 | 0.60 |
| always go · always hold (noise) | 4.61 · 4.10 | 0.46 · 0.54 |
| **one bit → noise** | 4.51 | 0.49 |
| pick one of 4 samples → noise | 4.10 | 0.60 |
| **correction in cm → residual** | 4.63 | 0.49 |
| the same bit → residual (+3 cm along the policy's mean, or stop) | 5.53 | 0.57 |

- Primary: one bit → noise minus correction → residual = −0.12 cm, 95 % interval −0.78 to +0.65: **no difference**.
- Astra says "go" at 32 of 35 states, so its bit carries almost no information. No interface beats the policy without a command.
- With the *same* bit, the noise is 1.02 cm better than the residual above (−1.96 to +0.01, p = 0.052, Holm 0.10; not significant).

## Results, the gate before part B

Failed. The hand never came closer than 30 cm to the object in 10 episodes and lifted nothing, so **part B was not run**.

## Conclusion

No advantage for the noise in the go / hold case. Astra cannot tell from the images when the human goes, and the closed-loop question is still open, because the substitute scene does not
work for this policy (this says nothing about a real DROID robot).

## Caveats

35 states; droid_100 is part of the training data; whether a pause is right may not be visible in the images at all.

Files: [a1/summary.md](../../../results/gripper_commands/go_or_hold/a1/summary.md), [b0/summary.md](../../../results/gripper_commands/go_or_hold/b0/summary.md). Code: `experiments/gripper_commands/go_or_hold/`.
