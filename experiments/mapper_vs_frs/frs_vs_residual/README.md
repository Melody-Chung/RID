# Flow reversal steering against a shrunk residual and the noise mapper

**In short.** With the same direction commands on 12 tasks (n = 120), FRS (0.40), a residual shrunk to the same strength (0.36) and the noise mapper without any inversion (0.43) are not told apart. Trained on the same demonstrations, a residual policy does at least as well as a noise policy.

## Run

```bash
bash experiments/mapper_vs_frs/frs_vs_residual/run_steering.sh        # task selection, calibration, 8 arms x 160 episodes
bash experiments/mapper_vs_frs/frs_vs_residual/run_distill.sh         # noise policy (DSBC) against residual policy
bash experiments/mapper_vs_frs/frs_vs_residual/run_bowl_confirm.sh    # pre-registered follow-up on the bowl tasks
```

## Steering with direction commands

**Question.** FRS (arXiv 2606.13675) replaces the policy's translation by a commanded direction and inverts the result to noise. Its inversion pulls the action back toward the policy. Does that do more than a plain residual of the same strength, and is the inversion needed?

**Design** ([DESIGN.md](DESIGN.md), written before the runs)

- pi0.5-LIBERO. An oracle gives one sign per axis for every chunk (toward the object, then toward the container). 16 libero_90 tasks × 10 start states, paired across arms. The 12 tasks pi0.5 mostly fails alone decide (n = 120).
- λ = 0.53 is the share of the command FRS keeps, measured on 11,346 calibration chunks. The shrunk residual and the λ-mapper use the same λ.

| Arm | What is executed | Success, 12 tasks | \|z\|²/n of the noise |
|---|---|---:|---:|
| pi0.5 alone | its own noise | 0.03 | 1.00 |
| Reference executed | the commanded translation itself | 0.38 | 1.00 |
| FRS, our variant | reference inverted to noise, decoded again | 0.40 | 1.89 |
| FRS, the paper's setting | rotation and gripper reference 0, noise averaged over the rows | 0.35 | 1.71 |
| Shrunk residual | pi0.5's chunk + λ × (command − its translation) | 0.36 | 1.00 |
| Hybrid | shrunk residual far away, FRS within 8 cm | 0.38 | 1.17 |
| Noise mapper, full command | matching noise dimensions pushed, no inversion | 0.39 | 3.25 |
| **Noise mapper, λ × command** | the same at FRS's strength | **0.43** | 2.16 |

| Paired difference (n = 120) | Difference | 95 % interval | p |
|---|---:|---|---:|
| FRS − shrunk residual | +0.04 | −0.05 to +0.14 | 0.49 |
| λ-mapper − FRS, the paper's setting | +0.08 | 0.00 to +0.17 | 0.10 |
| λ-mapper − shrunk residual | +0.08 | −0.02 to +0.16 | 0.14 |
| λ-mapper − FRS, our variant | +0.03 | −0.07 to +0.13 | 0.62 |

- Every steered arm is far above pi0.5 alone. **No steered arm is significantly better than another.**
- By the preset rules, FRS equals a shrunk residual of its own strength, and the mapper delivers the requested offset (median ratio 1.00 at full strength, 0.98 at λ).
- The mapper needs no inversion; its push is solved for every chunk with a few forward passes of the policy.

<p><img src="../../../results/mapper_vs_frs/frs_vs_residual/steering/fig_success.png" width="90%" alt="Success per task and arm"></p>

Files: [summary.md](../../../results/mapper_vs_frs/frs_vs_residual/steering/summary.md) (per task, per arm, all pairs)

## Do the bowl tasks favour the noise?

## Question

With coarse direction commands (pi0.5, 12 tasks, n = 120), the noise mapper reached 52/120 and the scaled residual 43/120 (p = 0.14).
Split by object afterwards, the whole lead came from three bowl → plate tasks (23 vs 13 of 30, p = 0.002). Does it hold on new starts?

## Design

Tasks 13, 14, 36; new seeds 110–129; same settings; 60 paired starts per arm. Rule written before the run
(`experiments/mapper_vs_frs/frs_vs_residual/DESIGN_bowl_confirm.md`): confirmed only if noise > residual with p < 0.05 (exact McNemar) on the new pairs.

## Results

| starts | n | pi0.5 alone | noise mapper | residual | only noise / only residual | p |
|---|---|---|---|---|---|---|
| old | 30 | 2 | 23 | 13 | 10 / 0 | 0.002 |
| **new (decides)** | 60 | 6 | 39 | 41 | 10 / 12 | 0.83 |
| pooled | 90 | 8 | 62 | 54 | 20 / 12 | 0.22 |

## Conclusion

Not confirmed: the bowl lead was found by splitting the data after seeing it, and it is absent on new starts. Both routes are far above pi0.5 alone.
With all 90 bowl starts, and every task weighted equally, the 12-task average is 0.41 (noise) vs 0.40 (residual).

## Caveats

One command strength (0.53), one model, three similar tasks; food, mugs and pan were not rerun. Data: [bowl_confirm_summary.json](../../../results/mapper_vs_frs/frs_vs_residual/bowl_confirm/summary.json).

## Training a policy on the steered episodes

**Question.** DSBC learns to output noise from FRS demonstrations. Is the noise space a better place to learn in than the action?

**Design.** 320 FRS episodes are collected with the oracle commander; per task a ridge regression on pi0.5's features is trained on the successful ones, to output either the noise (DSBC) or a residual. Evaluation without a commander on new start states: 12 tasks, n = 120 per arm, normal start and a start moved by 6 cm.

| Learned policy | Normal start | Start moved 6 cm |
|---|---:|---:|
| pi0.5 alone | 0.30 | 0.34 |
| Noise policy (DSBC) | 0.58 | 0.41 |
| Residual policy, 6 dimensions | 0.61 | **0.54** |
| Residual policy, translation only | **0.68** | 0.50 |

- Normal start: noise and residual are not told apart (−0.03, p = 0.75). After the 6 cm move the residual policy is ahead (−0.13, −0.23 to −0.04, p = 0.011).

**Caveats.** One learner type, trained per task. A second round with demonstrations made by the paper's FRS and by the mapper was started and stopped; its few finished tasks are in the raw data only.

Files: [summary.md](../../../results/mapper_vs_frs/frs_vs_residual/distill/summary.md)
