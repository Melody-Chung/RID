# When does a flow policy commit to a mode?

**In short.** At the noise itself. A linear probe reads the mode from the noise with AUC 0.91 / 0.97 / 0.89 (pi0.5-DROID / pi0-DROID / pi0-LIBERO), there is no later step at which the choice is made, and a 1-sigma push along the probe direction flips the mode every time, more naturally than the same change added to the action.

## Run

```bash
bash experiments/policy_modes/mode_commitment/run.sh
```

Offline. Needs `frames.npz` of [noise_diversity](../noise_diversity) and the states of [noise_action_map/jacobian](../../noise_action_map/jacobian).

The full report with all figures is in Traditional Chinese: [REPORT.md](../../../results/policy_modes/mode_commitment/REPORT.md), [related work](../../../results/policy_modes/mode_commitment/related_work.md), [plan](DESIGN.md). Summary in English:

## Question

At a fixed observation a flow policy often has two behaviours (grasp / not yet, left / right). Is the choice made at some middle step of the 10 denoising steps, so that a cheap push at that step selects the mode?

## Design

- 512 noises per state, all intermediate denoising states saved; modes = two clusters of the 8-step hand motion, or a split gripper command.
- pi0.5-DROID and pi0-DROID on 184 logged frames, pi0-LIBERO on 517 closed-loop states. States are split by episode into *dev* (tuning) and *test* (run once, everything frozen).
- Pushes at step k along: a probe direction, a mean-difference direction, a random direction; against the same change added to the action, renoise-and-reject, and best-of-N.

## Results (dev; the test split repeats every conclusion)

| | pi0.5-DROID | pi0-DROID | pi0-LIBERO |
|---|---:|---:|---:|
| Probe AUC from the noise (step 0), 512 samples | 0.91 | 0.97 | 0.89 |
| Commitment step (first step where a small disturbance no longer flips the mode) | 0 | 0 | 0 |

| Way to flip the mode (pi0.5-DROID, 42 states) | Flips | Distance from the target mode's own samples (1 = natural) |
|---|---:|---:|
| Push the noise along the probe direction, 1 sigma | 1.00 | **1.15** |
| Same change added to the action (residual) | 1.00 | 1.58 |
| Random noise direction | 0.12 | 2.33 |
| Renoise and reject (1.5 tries on average) | 1.00 | 1.09 |

- **There is no commitment step.** The mode is fixed by the noise, almost linearly; later steps only cost more.
- **The earlier negative result was a sample-size artifact**: with 32 samples per state the AUC is 0.61–0.69.
- **Finding the direction is the bottleneck.** With 32 samples per state spent on finding it, steering loses to best-of-N. For the gripper one direction works across states, and then rare modes (under 5 % of the samples) are reached in 100 % of the cases at 80 network evaluations, against 26 % for best-of-N.

<p><img src="../../../results/policy_modes/mode_commitment/figs/F8_revisions_dev.png" width="100%" alt="Naturalness of a noise push against an action residual, and cost of reaching a mode"></p>

## Caveats

Open loop: no success rates. Modes are clusters of short motions. The best push still only flips to something the policy already does.
