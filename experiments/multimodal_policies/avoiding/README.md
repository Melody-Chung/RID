# D3IL Avoiding: obstacles between the ways

**In short.** Even where a jump between two routes hits an obstacle, the best residual reaches the commanded gap and the goal more often (0.59) than the noise (0.20). The noise crashes less (0.08 against 0.40), mostly because it leaves the route unchanged.

## Run

```bash
bash experiments/multimodal_policies/avoiding/run.sh
```

Needs the D3IL simulator and demonstrations ([docs/INSTALL.md](../../../docs/INSTALL.md), [docs/DATA.md](../../../docs/DATA.md)).

## Question

In Push-T (`pusht`) nothing lies between the two ways, so a large residual jump costs nothing. Here an obstacle lies between them
and touching it ends the episode. Does choosing through the noise now beat pushing the actions?

## Design

([DESIGN](DESIGN.md); D3IL Avoiding: a Franka arm moves a rod past three rows of obstacles to a goal line)
- 2, 3 and 4 gaps in rows 1, 2 and 3 give 24 routes. The 96 human demos cover all of them evenly. One fixed start pose.
- Policies trained from scratch by imitation: flow matching, state input, 19 M parameters, 3 seeds, snapshots from 2,000 to 40,000 steps.
- Part A: success alone, and the "second way": how often fresh noise at the decision point leads through another gap.
- Part B: run the policy, then command the **neighbouring** gap at one row with the same noise. The command comes early (row 1: at the
  start, 18 cm before the row; rows 2 and 3: 10–16 cm, median 13) or late (≤ 10 cm, median 6–8). 50 paired episodes × 3 rows × 2 timings × 3 seeds. Strengths were tuned on separate episodes.
- Success = the commanded gap was taken **and** the goal line was reached without a collision.
- Arms: noise push (≤ 2 sigma along one fitted direction), best of 8 noises, and three residuals: a jump, a ramp over 5 steps, and a
  controller that moves toward the commanded gap at every step (at most 1.25–5 cm per step). The controller was the best residual in every tuning.
- Rule fixed before the run: noise must beat the best residual by 20 points; −10 or worse means the residual is better.

## Result 1: the policy keeps a second way only at the first obstacle

| Training steps | Success alone | Routes used (of 24) | Second way, early: row 1 / 2 / 3 | Second way, late: row 1 / 2 / 3 |
|---:|---:|---:|---|---|
| 2,000 (used in part B) | 0.91 | 21.7 | 0.54 / 0.07 / 0.19 | 0.00 / 0.00 / 0.10 |
| 10,000 | 0.98 | 23.3 | 0.52 / 0.00 / 0.02 | 0.00 / 0.00 / 0.02 |
| 40,000 | 1.00 | 22.7 | 0.43 / 0.00 / 0.01 | 0.00 / 0.00 / 0.00 |

All routes are still used, but the policy fixes the later gaps by how it passes the earlier ones, not by later noise.

## Result 2: commanded gap taken and goal reached

(mean of 3 seeds; in brackets: collisions)

| Arm | 2,000 steps, all | early | late | 40,000 steps, all | early | late |
|---|---:|---:|---:|---:|---:|---:|
| Policy alone, new noise | 0.11 (0.06) | 0.19 | 0.03 | 0.08 (0.01) | 0.15 | 0.00 |
| **Noise push** (≤ 2 sigma) | **0.20** (0.08) | 0.38 | 0.01 | **0.15** (0.00) | 0.29 | 0.00 |
| Best of 8 | 0.23 (0.09) | 0.41 | 0.04 | 0.16 (0.00) | 0.31 | 0.00 |
| Residual as large as the noise push | 0.02 (0.20) | 0.04 | 0.01 | 0.03 (0.01) | 0.05 | 0.00 |
| Residual, jump | 0.30 (0.59) | 0.38 | 0.22 | 0.26 (0.55) | 0.36 | 0.16 |
| Residual, ramp | 0.32 (0.37) | 0.50 | 0.13 | 0.29 (0.39) | 0.48 | 0.09 |
| **Best residual** (controller) | **0.59** (0.40) | 0.77 | 0.42 | **0.55** (0.40) | 0.83 | 0.27 |

- **Noise minus best residual: −40 points** (95 % interval −43 to −36; every seed −37 or lower); at 40,000 steps also −40 (−44 to −37).
- **Large jumps do fail here**, as intended: more than half of them crash. A controller that corrects at every step does not need the jump.
- The noise push hardly ever crashes, mostly because it leaves the route unchanged.

## Result 3 (post hoc): only the cell with a real second way, row 1, early

(n = 150)

| Arm | 2,000 steps | collisions | 40,000 steps | collisions |
|---|---:|---:|---:|---:|
| Noise push | **0.94** | 0.06 | 0.87 | 0.01 |
| Best residual (controller) | 0.83 | 0.17 | **0.94** | 0.06 |
| Ramp | 0.87 | 0.13 | **0.95** | 0.05 |
| Jump | 0.62 | 0.22 | 0.63 | 0.13 |

Noise minus controller: +11 points (+4 to +19) at 2,000 steps, −7 (−13 to 0) at 40,000 steps. The noise collides less in both.

## Result 4 (follow-up, open loop): one noise direction does move the hand the same way at every state, but only a little

(98 states of the policies' own
episodes; direction fitted on half of the episodes, tested on the other half; 3 seeds)

| | 2,000 steps | 40,000 steps |
|---|---:|---:|
| Cosine between the x directions of two states (0 = unrelated) | **0.74–0.78** | 0.12–0.15 |
| Shared x push of 2 sigma: states where the hand moves the right way (random direction: 0.5) | **1.00** | 0.70–0.86 |
| … hand motion in x over the 5 executed steps (median state) | 0.66–0.94 cm | **0.01 cm** |
| Shared x push of 8 sigma | 1.00, 5.0–5.3 cm | 0.98–1.00, 0.2–0.3 cm |
| Nothing fitted: the same push on the x entry of all 16 noise rows, 2 sigma | 1.00, 0.56–0.81 cm | 0.64–0.82, ≤ 0.01 cm |
| `direction_templates`'s recipe (own chunk ± 0.25, inverted): direction recognised from the noise (chance 0.25) | 0.98–0.99 | 1.00 |
| `flow_inversion` 1c's recipe: averaged template added at new states, right way | 1.00 | 1.00 |
| Norm of that template (a whole ordinary noise: 5.7) | 5.9 | 13.4 |

The x directions of two separately trained policies agree too (cosine 0.99 at 2,000 steps, 0.80–0.86 at 40,000). Changing to the neighbouring gap needs 10–15 cm
at rows 2 and 3, so a 2-sigma push of under 1 cm per re-plan acts as a small offset; it changes the route only where the policy itself is undecided (the start).

## Result 5 (post hoc): the distance at which the command starts decides a lot

(2,000 steps, all rows pooled; success)

| Distance to the row (cm) | 4–6 | 6–8 | 8–10 | 10–12 | 12–14 | 14–16 | 18 (start) |
|---|---:|---:|---:|---:|---:|---:|---:|
| n | 88 | 130 | 218 | 82 | 73 | 110 | 150 |
| Noise push | 0.00 | 0.02 | 0.02 | 0.02 | 0.10 | 0.19 | 0.94 |
| Best residual | 0.06 | 0.48 | 0.64 | 0.62 | 0.79 | 0.85 | 0.83 |

Distance is mixed with the row here (18 cm is always row 1), so this is a lead for a planned sweep, not a clean effect.

<p><img src="../../../results/multimodal_policies/avoiding/fig_modes.png" width="95%" alt="avoiding: routes of the demos and the policy, second way over training"></p>

<p><img src="../../../results/multimodal_policies/avoiding/fig_steer.png" width="95%" alt="avoiding: success, collisions and naturalness by arm"></p>

<p><img src="../../../results/multimodal_policies/avoiding/fig_paths.png" width="80%" alt="avoiding: example paths per row and timing"></p>

## Conclusion

- By the rule, the residual is the better knob, even where crossing between ways is punished.
- The noise can only pick a route that the policy still offers. That is one of six cells here; elsewhere it does nothing.
- Where the second way exists, the noise beats a jump clearly (+32 and +24 points) and collides less than every residual. Its advantage over a tuned
  controller appears only in the early policies.

## Caveats

- The residuals know the position of the commanded gap and the controller uses feedback; the noise push only knows the side.
- The gate for "has a second way" (≥ 0.25) passed at 2,000 steps on the mean of the three rows (0.27), which row 1 carries alone.
- Result 3 was not planned as a headline. Its interval treats the 150 episodes as independent, although there are only 3 trainings.
- Two base episodes repeated with a command of strength 0 differed by up to 3.3 mm (simulator history).
- A small policy on states and one task. The pi0.5 check (step S7) was not run.

Files: [summary.md](../../../results/multimodal_policies/avoiding/summary.md), [summary.json](../../../results/multimodal_policies/avoiding/summary.json), [one-time jump, seed 0](../../../results/multimodal_policies/avoiding/flow_s0_k2_one_jump_rates.json),
[shared direction](../../../results/multimodal_policies/avoiding/shared_direction). Code:
`experiments/multimodal_policies/avoiding/` (conda envs `pusht` and `d3il`). Videos: `runs/multimodal_policies/avoiding/videos/`, `runs/multimodal_policies/avoiding/videos_seed0_jump/` (local).
