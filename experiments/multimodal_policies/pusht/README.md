# Push-T: a policy whose data really has two ways

**In short.** While the policy still has both ways (early in training) the noise selects one in 0.97 of the cases, but the best residual does so in 0.99; the noise keeps the action more natural. After full training the second way is gone and the noise push does nothing.

## Run

```bash
bash experiments/multimodal_policies/pusht/run.sh
```

Needs the Push-T replay file and the `pusht` environment ([docs/INSTALL.md](../../../docs/INSTALL.md), [docs/DATA.md](../../../docs/DATA.md)).

## Question

LIBERO policies hardly ever have two different plans at one state, so the noise has little to choose from. In a task with
two real modes, (1) are the modes in the noise, and (2) is pushing the noise better than adding an offset to the action?

## Design

([DESIGN](DESIGN.md); Push-T: a round pusher moves a T-shaped block onto a goal)
- The goal is mirror-symmetric. When the block and the pusher lie on the mirror axis, going around the block to the left or to the right is equally good.
- Data: 206 public human demos.
  - `both`: every demo plus its mirror image, so each way occurs 50 / 50.
  - `one-side` (control): the same number of demos, every first turn in the same direction.
  - `human`: the original demos.
- Policies trained from scratch: flow matching, state input, 19 M parameters, 40,000 steps. 3 seeds for `both` and `one-side`, 1 for
  `human`, 1 regression policy (no noise).
- Part A: 40 symmetric states, many noises each. A policy "has both ways" at a state if the rarer way has ≥ 25 % of the rollouts.
- Part B: first run the policy, then command the **other** way with the same start and the same noise. 100 paired episodes per policy.
  Success = the commanded way was taken and the block covers ≥ 80 % of the goal. Arms:
  - **noise push**: 0.5–2 sigma along one direction that was fitted on other states;
  - **best residual**: an offset of 10–300 px added to the action targets;
  - **matched residual**: the same offset, but only as large as the motion that the noise push causes;
  - **best of 8**: draw 8 noises and keep the one whose action goes most toward the commanded way;
  - **random push**: a random noise direction of the same size.
- Strengths were tuned on separate states. Rule fixed before the run: noise must beat the best residual by 20 points on `both`.

## Result 1 (as planned): the fully trained policy has no second way left, although the data is 50 / 50

At 40,000 steps, both ways appear at
1 % of the symmetric states. The planned gate was 50 %, so the planned comparison stops here. The policies perform well (coverage 0.95, demos
0.90) and each picks one way per state.

## Result 2 (follow-up, decided after the first policy): the second way disappears during training while performance stays

| Training steps (`both`) | Seeds | Coverage | States with both ways | Noise share, symmetric states | Error on training data (px) | Error on new data (px) | Spread over noises, new data (px) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 3 | 0.79 | 0.55 | 0.74 | 16.6 | 16.4 | 22.1 |
| **2,000** | 3 | **0.93** | **0.71** | 0.69 | 14.3 | 14.1 | 14.8 |
| 5,000 | 3 | 0.95 | 0.42 | 0.64 | 11.0 | 12.9 | 9.7 |
| 10,000 | 2 | 0.95 | 0.16 | 0.50 | 7.4 | 13.1 | 6.0 |
| 20,000 | 2 | 0.95 | 0.11 | 0.20 | 4.8 | 13.5 | 3.1 |
| **40,000** | 3 | **0.95** | **0.01** | 0.02 | 3.0 | 14.7 | 0.8 |

The likely reason is memorising. Every exact observation occurs once in the data, with one action, so a long-trained network can fit the data without using
the noise. On new observations it is still 15 px wrong, but its samples differ by only 0.8 px: it is confidently wrong.

## Result 3 (follow-up): commanded to go the other way

(success; mean of 3 seeds)

| Arm | 2,000 steps, `both` (two ways at 71 % of states) | 40,000 steps, `both` (one way per state) | 40,000 steps, `one-side` |
|---|---:|---:|---:|
| Policy alone, new noise | 0.42 | 0.01 | 0.00 |
| **Noise push** (≤ 2 sigma) | **0.97** | **0.04** | 0.01 |
| **Best residual** (160–250 px) | **0.99** | **1.00** | 1.00 |
| Matched residual | 0.72 | 0.00 | 0.00 |
| Best of 8 | 0.93 | 0.02 | 0.00 |
| Random push | 0.07 | 0.00 | 0.00 |
| Distance from the policy's own actions, noise push · best residual (1 = its own) | 1.1 · 9.0 | 1.1 · 124 | 1.2 · 219 |

- **With two ways present, the noise push works but does not beat the residual**: 0.97 against 0.99 (−2 points, 95 % interval −4 to 0).
  It beats a residual of the same size (+26 points), and 1–2 sigma are enough.
- **What noise does better is stay natural**: its action is one that the policy would have produced itself (1.1). The best residual is 9
  times further away. In Push-T this does not cost success.
- **Without a second way, the noise push does nothing** (0.04), while the residual still works (1.00).
- Best of 8 almost matches the push (0.93) and needs no fitted direction.

<p><img src="../../../results/multimodal_policies/pusht/fig_modes.png" width="95%" alt="pusht: paths of the pusher at two symmetric states for four policies"></p>

*Path of the pusher until it first touches the block, one line per noise. After 2,000 steps the policy uses both ways, after 40,000 steps only one. Regression averages
the two ways and drives straight into the block.*

<p><img src="../../../results/multimodal_policies/pusht/fig_steer.png" width="95%" alt="pusht: modes over training, memorising, commanded side by arm, distance from the policy's own actions"></p>

## Conclusion

- By the rule: even with real modes, the noise push does no better than a tuned residual. The negative results on LIBERO are not only LIBERO's fault.
- The noise can only choose among behaviours that the policy still has, and long training on few demos removes them, even when the data
  has both. Checking the modes of the **trained policy** comes before any noise steering; two modes in the data are not enough.
- Noise steering has one measured advantage: the steered action stays one of the policy's own. It can only pay off in a task where
  unnatural actions fail, and Push-T is not such a task.

## Caveats

- Results 2 and 3 were not in the original plan. The 2,000-step snapshot was chosen by a rule written down before any steering run (the latest step
  at which `both` still has two ways at ≥ 50 % of the states and coverage ≥ 0.80). Seed 2 alone has two ways at only 38 % of the states.
- The `one-side` control is imperfect. At 2,000 steps these policies still go both ways (rarer side 42 %), so they are no control there (noise 0.84, best
  residual 1.00). At 40,000 steps each state has one way, but seed 1 picks the unexpected side at 38 % of the states, so the gate of ≤ 5 % fails (20 %).
- The comparison "two ways" against "one way" therefore also differs in training length.
- The noise push was limited to 2 sigma. A stronger, out-of-distribution push was not tested on the 40,000-step policies.
- Memorising is the explanation that fits the errors. It was not tested by adding data or regularisation.
- One task, state input, 185 training demos, a small network. Whether large VLAs lose their modes in the same way was not tested.

Files: [summary.md](../../../results/multimodal_policies/pusht/summary.md), [summary.json](../../../results/multimodal_policies/pusht/summary.json). Code: `experiments/multimodal_policies/pusht/` (`data.py`,
`train.py`, `part_a.py`, `part_b.py`, `memorize.py`, `analyze.py`; conda env `pusht`).
