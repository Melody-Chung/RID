# Stored noise skills

**In short.** The noise at a decision point carries the direction, and the same direction in independently trained policies. Stored as reusable “noise skills” it ties a held residual (0.46 against 0.44), collides less, and loses to a residual on the first 5 steps (0.59).

## Run

```bash
bash experiments/multimodal_policies/noise_skills/run.sh
```

Uses the policies of [avoiding](../avoiding).

## The noise → route map

### Question

`avoiding` found one noise direction that moves the hand sideways at every state. Do whole routes separate along it? If the noises of "one gap
up" and "one gap down" lie in different places, and in the same places at every state, they can be stored and reused as skills (`noise_skills`).

### Design

([DESIGN](DESIGN_map.md); D3IL Avoiding, the 2,000-step policies of `avoiding`, 3 seeds, nothing trained)
- Decision point: the step at which the hand passes a row (row 1: the start). 13 states per policy (1 / 6 / 6 for rows 1 / 2 / 3), from its own episodes.
- The same 128 ordinary noises at every state. Outcome: the gap of the next row and the x position where the hand crosses it.
- `one`: the noise is used for the first chunk only (5 steps), then fresh noise. `held`: the same noise at every re-plan until the row is passed.
- Shared direction: mean over the **other** states of cov(noise, crossing x), so every number below is for a state that was not used to fit the direction.

### Results

(mean of 3 seeds; noise held, in brackets: first chunk only)

| | Row 1 | Row 2 | Row 3 |
|---|---:|---:|---:|
| Second way: noises that do not take the most frequent gap | 0.40 (0.26) | 0.10 (0.10) | 0.31 (0.23) |
| Correlation of the shared direction with the crossing x (gate: ≥ 0.5) | **0.74** (0.52) | 0.58 (0.41) | 0.44 (0.38) |
| Noises beyond ±1.5 sigma: gap moved the pushed way (gate: ≥ 0.60) | **1.00** (0.71) | 0.20 (0.18) | 0.43 (0.41) |
| Passes the gates | **yes** (yes) | no (no) | no (no) |

- **The direction is shared**: between trainings the cosine is 0.97–0.98. Row 1 uses a direction fitted on rows 2 and 3 only.
- **Holding the noise works better than using it once** at every row: later random re-plans undo part of the first one (the first noise explains 45–64 % of the crossing variance).
- **Rows 2 and 3**: the noise shifts the crossing position, but rarely far enough for another gap.
- PCA of the raw noise shows no groups, as it must: ordinary noise has no preferred axis. The groups appear along the shared direction.

<p><img src="../../../results/multimodal_policies/noise_skills/map/fig_dose.png" width="95%" alt="noise_skills (map): gap taken by projection of the noise on the shared direction"></p>

<p><img src="../../../results/multimodal_policies/noise_skills/map/fig_noise.png" width="95%" alt="noise_skills (map): paths, PCA and shared direction for one state per row"></p>

### Conclusion

"up" and "down" have their own, state-independent places in the noise, but for this policy only the first decision hangs on them.

### Caveats

- `fig_noise` shows the state of each row with the largest second way (seed 0), so it looks better than the average state.
- Row 1 has one state, and 26 noises beyond ±1.5 sigma (counted only where the gap can move that way).
- The gap shift is counted among hands that reach the row. Episodes that crash before it (3–12 % with held noise) are not in it.

Files: [summary.md](../../../results/multimodal_policies/noise_skills/map/summary.md), [summary.json](../../../results/multimodal_policies/noise_skills/map/summary.json). Code: `experiments/multimodal_policies/noise_skills/`.

## Skills made from the map

### Question

`noise_skills` (map) found that "up" and "down" have their own places in the noise. Can the noises of one behaviour be stored as a skill (their mean and
standard deviation) and drawn from at any new state? Is that better than adding the same fixed offset to the actions at every state?

### Design

([DESIGN](DESIGN.md), decision rule fixed before the run; D3IL Avoiding, the 2,000-step policies of `avoiding`, 3 seeds, policy frozen)
- Command: right after the hand has passed a row (row 1: at the start), take the neighbouring gap of the next row, up or down, and still reach the goal without a collision.
- Six skills (3 rows × up / down). `skill_b4` = mean and sd of `noise_skills` (map)'s successful noises. `skill` = the same after 3 rounds of refinement (draw 40 noises, try them in the
  simulator, move toward the best 10). An episode draws one noise and holds it until the row is passed.
- Every arm has **one fixed setting per row and direction**, chosen on separate calibration episodes, the same at every state.
- 150 paired test episodes per arm and seed, on start noises that neither the map nor the calibration used.

### Results

(450 episodes per arm; seeds 0 / 1 / 2 in brackets)

| Arm | Commanded gap and goal reached | Row 1 | Row 2 | Row 3 | Collisions | First steered chunk, distance from the policy's own chunks (cm) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary noise, held (chance level) | 0.24 (0.18 / 0.25 / 0.29) | 0.39 | 0.15 | 0.17 | 0.10 | 0.10 |
| Noise skill, the map's mean and sd only | 0.36 (0.36 / 0.33 / 0.39) | 0.62 | 0.20 | 0.26 | 0.10 | 0.11 |
| **Noise skill, refined** | **0.46** (0.48 / 0.45 / 0.46) | 0.79 | 0.28 | 0.32 | **0.11** | 0.12 |
| One noise skill per direction for all rows | 0.45 (0.48 / 0.43 / 0.43) | 0.80 | 0.27 | 0.28 | 0.12 | 0.11 |
| Push along the map's shared direction (one number) | 0.46 (0.46 / 0.43 / 0.50) | 0.85 | 0.21 | 0.33 | 0.14 | 0.13 |
| Skill mean turned to a random direction (control) | 0.23 (0.17 / 0.23 / 0.28) | 0.42 | 0.11 | 0.15 | 0.09 | 0.10 |
| **Fixed residual, held until the row is passed** | **0.44** (0.39 / 0.48 / 0.45) | 0.73 | 0.32 | 0.27 | **0.34** | 0.70 |
| Fixed residual, first 5 steps only | **0.59** (0.55 / 0.59 / 0.63) | 0.93 | 0.49 | 0.35 | 0.19 | 1.82 |
| Residual as large as the skill's own displacement | 0.10 (0.16 / 0.07 / 0.08) | 0.23 | 0.01 | 0.07 | 0.18 | 0.20 |
| Feedback controller (reference: knows where the gap is) | 0.83 (0.86 / 0.79 / 0.84) | 0.73 | 0.81 | 0.95 | 0.17 | 1.84 |

| Paired difference, points (95 % interval) | Commanded gap and goal | Collisions |
|---|---:|---:|
| **Skill − held residual (the decision rule)** | **+2 (−3 to +8)** | **−24 (−28 to −19)** |
| Skill − residual on the first 5 steps | −13 (−19 to −7) | −8 (−12 to −4) |
| Skill − ordinary noise | +23 (+19 to +26) | +1 (−3 to +5) |
| Skill − residual of the same size | +36 (+31 to +41) | −7 (−12 to −2) |
| Skill − push along the shared direction | +0 (−5 to +5) | −3 (−8 to +1) |

1. **By the rule: no advantage in success** (+2 points, inside ± 10). The held residual collides three times as often, mostly at rows 2 and 3 (0.53 and 0.43).
2. **The simplest residual is the best fixed command**: an offset on the first 5 steps only, then the policy alone (0.59), although it starts with an action the policy would
   never take (1.82 cm away from its own).
3. **The skill is real**: twice the chance level, and the same noise turned to a random direction does nothing (0.23). It needs very little displacement: a residual of the same
   size reaches 0.10.
4. **It works only at row 1** (criterion: ≥ 0.60 and 20 points above ordinary noise). When it fails it fails safely: in 0.38 of all episodes the policy just takes its own gap and reaches the goal
   (held residual 0.11).
5. **Storing a distribution adds nothing over the direction**: a one-number push along the map's shared direction does as well. One skill per direction is enough for all rows.
6. After the fact ([posthoc](../../../results/multimodal_policies/noise_skills/skills/posthoc/posthoc.md)): where ordinary noise already takes the commanded gap in 30 % or more of the episodes, the skill reaches 0.70; where it does so in
   less than 10 %, 0.21 (first-5-steps residual 0.81 and 0.42).

<p><img src="../../../results/multimodal_policies/noise_skills/skills/fig_arms.png" width="95%" alt="noise_skills: success, collisions and naturalness by arm"></p>

<p><img src="../../../results/multimodal_policies/noise_skills/skills/fig_paths.png" width="80%" alt="noise_skills: example paths per row and direction, seed 0"></p>

<p><img src="../../../results/multimodal_policies/noise_skills/skills/fig_skills.png" width="95%" alt="noise_skills: the six noise skills, seed 0"></p>

### Conclusion

A noise skill can be stored and reused at new states, and it is the safer command. It does not reach the goal of the command more often than a fixed residual, because it can only
choose among routes the policy still offers, and at rows 2 and 3 this policy mostly offers one.

### Caveats

- The comparison with the first-5-steps residual was not the decision rule, but it is the stronger baseline.
- The skill had 480 calibration episodes per row and direction, the residual 156. The skill did not win in spite of that.
- In seed 0 the held residual of "row 2 up" was tuned to 2.5 cm per step: it leaves the obstacle field and comes back, which counts as a success.
- In `fig_skills` the two clouds are drawn along the line that joins them, so they separate by construction. That they work is shown by the success rates only.
- Result 6 uses the 317 of 450 episodes whose situation has at least 3 other episodes to estimate from.
- A small policy on states, trained for 2,000 steps, and one task.

Files: [summary.md](../../../results/multimodal_policies/noise_skills/skills/summary.md), [summary.json](../../../results/multimodal_policies/noise_skills/skills/summary.json), [posthoc](../../../results/multimodal_policies/noise_skills/skills/posthoc). Code: `experiments/multimodal_policies/noise_skills/`. Videos (seed 0): `runs/multimodal_policies/noise_skills/skills/videos/` (local).
