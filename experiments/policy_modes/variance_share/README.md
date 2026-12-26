# How much of the action does ordinary noise decide?

**In short.** On trained tasks 1–2 % of the action variance: for sampled noise the fine-tuned models act as a function of the observation. A push chosen on purpose (8–10 sigma) still moves pi0's hand by 4 cm.

## Run

```bash
bash experiments/policy_modes/variance_share/run.sh
```

Needs the closed-loop states of [noise_action_map/jacobian](../../noise_action_map/jacobian).

## Question

Is a LIBERO-trained VLA still a policy v(observation, noise), or has it become v(observation)? If the noise stays
within about 2 standard deviations, how far can the action move?

## Design

([DESIGN](DESIGN.md); open loop, saved observations)
- Models: pi0-LIBERO and pi0.5-LIBERO, frozen.
- States: 120 from tasks they were not trained on (libero_90 tasks 33, 46, 58; the `jacobian` states) and 120 from tasks they were
  trained on (12 rollouts of libero_10).
- Per state: 256 ordinary noises, the same noises cut to ±2, the exact noise → action Jacobian (60 states per column), and measured
  pushes of 1–4 sigma along the most effective noise direction.
- **Noise share** = variance of the action caused by the noise / total variance of the action over all states. 0 means that the
  observation alone decides; 1 means that the noise alone decides.
- **Sigmas for 4 cm** = how many standard deviations the noise must move along its most effective direction to shift the hand
  by 4 cm over the 8 executed steps (4 cm is the steering distance of `vlm_planner` and `truncated_noise`).
- Rule fixed before the run: "effectively v(observation)" = noise share ≤ 0.10, and 4 cm within 2 sigma at ≤ 10 % of the states, and
  two motion clusters at ≤ 5 % of the states. "The noise has room" = share ≥ 0.25 or 4 cm within 2 sigma at ≥ 50 %. If the two state
  sets disagree, the trained tasks decide.

## Results

(medians over states)

| | pi0, unseen tasks | pi0, trained tasks | pi0.5, unseen tasks | pi0.5, trained tasks |
|---|---:|---:|---:|---:|
| **Noise share of the action variance** | 0.063 | **0.014** | 0.044 | **0.022** |
| 95 % interval (over episodes) | 0.055–0.107 | 0.011–0.077 | 0.031–0.113 | 0.015–0.032 |
| Noise share inside one task | 0.094 | 0.063 | 0.056 | 0.025 |
| Spread of the hand over noises, sd (cm); the mean motion is 4.3–5.1 cm | 0.60 | 0.46 | 0.40 | 0.27 |
| **Sigmas for 4 cm** | 6.7 | 8.7 | 10.0 | 15.0 |
| States where 2 sigma give 4 cm | 0 % | 0 % | 1 % | 0 % |
| Measured motion at 2 sigma, best direction (cm) | 1.02 | 0.85 | 0.70 | 0.54 |
| States with two motion clusters (1 % expected by chance) | 5.8 % | 1.7 % | 5.8 % | 3.3 % |
| Noise directions that hold 90 % of the effect (of 1600 · 320) | 6 | 7 | 6 | 7 |
| How much of the sample spread a linear map explains (R²) | 0.86 | 0.89 | 0.83 | 0.88 |
| Verdict by the rule | in between | **effectively v(observation)** | in between | **effectively v(observation)** |

- **On the trained tasks, the observation decides 98 % of the action.** On unseen tasks it is 94–96 %. Those two columns miss the
  "effectively v(observation)" verdict only by the cluster count (5.8 % against 5 %).
- **Training on a task shrinks the noise effect**: spread and reach are smaller on trained tasks for both models, and
  pi0.5 is tighter than pi0.
- **The map is simple**: close to linear, with nearly the same Jacobian for different noises (cosine 0.90–0.97). 6–7 directions carry 90 %.
- Wrist rotation on unseen tasks is the one place where pi0's noise has more say (share 0.32 for ry). For x, y and z it is 0.06 or less.

**A noise chosen on purpose can still move the hand** (after the main run, 30 states per column; motion in cm, in brackets
the size of the noise |z|²/n, ordinary = 1)

| Noise | pi0, unseen | pi0, trained | pi0.5, unseen | pi0.5, trained |
|---|---:|---:|---:|---:|
| Largest motion among 256 random draws | 1.7 (1.0) | 1.4 (1.0) | 1.3 (1.0) | 0.9 (1.0) |
| Ordinary values, all signs lined up with the Jacobian | 3.1 (1.02) | 2.3 (1.02) | 1.6 (1.04) | 1.1 (1.04) |
| Every element at ±1.5, signs lined up | 5.5 (2.25) | 4.0 (2.25) | 3.9 (2.25) | 2.5 (2.25) |
| Push along one direction, sized for 4 cm (8–18 sigma) | **4.2 (1.06)** | **4.1 (1.08)** | 5.8 (1.54) | 7.0 (2.02) |

For pi0, an 8–10 sigma push hardly changes the total size of the noise, because it is spread over 1600 numbers. It looks
ordinary by its norm, but random sampling would never produce it. For pi0.5 (320 numbers) the same push is clearly out of distribution, and
it overshoots the 4 cm it was sized for.

<p><img src="../../../results/policy_modes/variance_share/fig_variance_share.png" width="95%" alt="variance_share: noise share, reach, measured pushes, singular values, sample clouds and chosen noises"></p>

## Conclusion

- The suspicion is right for **sampled** noise: on the tasks they were trained on, pi0-LIBERO and pi0.5-LIBERO act as v(observation), and
  noise within 2 sigma moves the hand by 1 cm or less.
- The noise input is not dead. It is a weak, nearly linear handle: a push along a known direction moves the hand by a set amount. This
  explains why noise steering worked in `vlm_planner` and `truncated_noise`, and why it behaved like an action offset there.
- |z|²/n alone does not show that a steering noise is in-distribution, at least for pi0: an 8-sigma push passes that check. The component along
  the pushed direction has to be reported as well.

## Caveats

- Open loop, 8 steps. Small differences could add up over an episode; this was not measured.
- The noise share depends on how varied the states are, so the share inside one task is listed too (0.025–0.094).
- The linear map breaks at states where the gripper is about to switch: the Jacobian check against finite differences falls to 0.33 (cosine) at
  one state of pi0.5, where 94–98 % of the sample variance is the gripper.
- Trained tasks: pi0 succeeded in 8 of 12 rollouts used to collect the states. Both models saw the same states.
- The DROID models and an untuned base model were not run.

Files: [summary.md](../../../results/policy_modes/variance_share/summary.md), [summary.json](../../../results/policy_modes/variance_share/summary.json). Code: `experiments/policy_modes/variance_share/` (`collect.py`,
`directed.py`, `analyze.py`, `run.sh`).
