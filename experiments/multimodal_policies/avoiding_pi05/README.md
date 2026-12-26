# A pi0.5 fine-tuned on Avoiding

**In short.** The fine-tuned pi0.5 keeps several routes, and the side it takes can be read from the recovered noise (0.91), even with a direction learned at other states. It is one graded sideways offset, not two separate noise clusters.

## Run

```bash
bash experiments/multimodal_policies/avoiding_pi05/run_routes.sh
bash experiments/multimodal_policies/avoiding_pi05/run_inversion.sh
```

Needs the third-party checkpoint named in [docs/DATA.md](../../../docs/DATA.md).

## Which routes does it take?

**Question.** Does a large VLA fine-tuned on data with 24 different routes keep more than one of them, and does the noise choose? ([DESIGN.md](DESIGN.md))

**Design.** pi0.5 fine-tuned on D3IL Avoiding by a third party; one fixed start, one closed-loop rollout per noise seed (50), and 128 noises decoded at 16 saved states.

**Results**

- 50 rollouts: success 22 %, collisions 56 %. The successes take **6 distinct routes** (the human demonstrations 24); route entropy 0.48 (0 = one route, 1 = all 24 equally).
- At 75 % of the saved states the chunk's end point splits into two groups along the sideways axis.
- The noise of the first chunk predicts the side at the first obstacle with AUC 0.79, the decoded chunk itself with 0.89.

<p><img src="../../../results/multimodal_policies/avoiding_pi05/routes/fig_routes.png" width="80%" alt="Routes of 50 rollouts from one start"></p>

**Caveats.** The checkpoint's input format was inferred from a small sweep, and success is low; read this as “several routes are left”, not as a benchmark.

Files: [summary.md](../../../results/multimodal_policies/avoiding_pi05/routes/summary.md)

## Is the recovered noise regular?

### Question

On LIBERO an inverted action edit gives a regular noise, but those policies have one mode per state. In D3IL Avoiding, people pass the same obstacle on the left or on the right. If both kinds of
demonstration are inverted at the same state, do their noises lie in two fixed places, and are those the same places at other states?

### Design

([DESIGN](DESIGN_inversion.md); written before any run)
- 96 human demonstrations, 3 decision points each (row 1 = the common start, where 48 go left and 48 right; rows 2 and 3 = where the hand passes the row before): 288 states.
- Policies: **pi0.5** fine-tuned on this task by a third party (`avoiding_pi05`), and the small policies of `avoiding` after 2,000 steps (several routes) and 40,000 steps (few routes), 3 seeds each.
- At every state: invert the demonstration, 8 of the policy's own chunks, and one own chunk pushed left / right / forward / back. Then decode everything again.
- Preset rule for "regular": side read from the noise at the start ≥ 0.80 (M1), **and** AUC ≥ 0.75 with the direction learned at the other two rows (M2), **and** in the swap test (noise recovered at the start,
  decoded at rows 2 and 3) "right" noise gives at least 0.30 more chunks to the right than "left" noise (M3).

### Results

(288 states per policy, 1 dropped for a bad inversion; median round-trip error ≤ 0.011)

| | pi0.5 | small, 2,000 steps | small, 40,000 steps |
|---|---:|---:|---:|
| M1: side read from the noise at the start (chance 0.50) | **0.91** (0.84–0.96) | 0.80 (0.799, just below) | 0.75 |
| the same, read from the action chunk itself | 0.88 | 0.98 | 0.98 |
| M2: direction from the other two rows, AUC (chance 0.50) | **0.92** (0.87–0.95) | 0.53 | 0.82 |
| M3: swap test, both rows | +0.29 (+0.15 to +0.46) | +0.39 | +0.31 |
| M3 at row 2 · row 3 | **+0.44** · +0.14 | +0.49 · +0.30 | +0.32 · +0.29 |
| Share of that direction on the sideways dim of the noise (rows 1 / 2 / 3; even = 0.50) | 0.91 / 0.85 / 0.96 | 0.77 / 0.55 / 0.55 | 0.83 / 0.92 / 0.95 |
| 4 pushes (left, right, forward, back) told apart (chance 0.25) | 1.00 | 1.00 | 1.00 |
| Noise size of a demonstration · of an own chunk (ordinary noise 1) | 1.27 · 0.74 | 1.65 · 1.65 | 2.19 · 1.51 |
| Preset rule | **just missed** (M3 0.289 against 0.30) | not met | not met |

Brackets: 95 % bootstrap over demonstrations (M3: over target states and source noises).

<p><img src="../../../results/multimodal_policies/avoiding_pi05/inversion/fig1_recovered_noise.png" width="95%" alt="avoiding_pi05 (inversion): sideways motion of the demonstrations against their recovered noise"></p>

- **It is a graded offset, not two clusters.** In pi0.5 the recovered noise grows with how far the demonstration goes sideways (row 1: the average over the sideways dim correlates 0.92 with the motion). A straight
  line explains the motion of ordinary samples as well as two levels do (R² 0.50 against 0.47). "Left" and "right" are the two ends of one line, on the noise dim that matches the action dim: the same
  diagonal map as on LIBERO (`direction_templates`, `jacobian`).
- **Where the policy has already chosen, the noise says less** (added after seeing the data). The policy alone goes the demonstration's way in 0.50 / 0.54 / 0.94 of its samples at rows 1 / 2 / 3 (pi0.5), and in
  0.50 / 1.00 / 1.00 (small, 2,000 steps). A demonstration that the policy would follow anyway needs no special noise. This explains the weak swap at row 3 of pi0.5 and the missing shared direction of the small policy.

### Conclusion

For the VLA, yes, with one preset number missed by a hair. The recovered noise of "left" and "right" is regular and largely the same at different states, because it is the sideways offset written in
the noise. It is not a separate code for each mode.

### Caveats

- One task with a 2-d action, and one pi0.5 checkpoint whose input format is partly guessed; alone it succeeds in only 22 % (`avoiding_pi05`).
- The demonstrations are probably training data of pi0.5 (its training set is not published).
- Open loop: whether such noise can be used in closed loop is `avoiding`, `noise_skills` (map), `noise_skills`.
- The label "regular at one state, partly shared" in the exported summary is not one of the categories written in the DESIGN.

Files: [summary.md](../../../results/multimodal_policies/avoiding_pi05/inversion/summary.md), [avoiding_pi05/inversion/inversion.json](../../../results/multimodal_policies/avoiding_pi05/inversion/inversion.json), [intervals.json](../../../results/multimodal_policies/avoiding_pi05/inversion/intervals.json), [check_modes.json](../../../results/multimodal_policies/avoiding_pi05/inversion/check_modes.json). Code: `experiments/multimodal_policies/avoiding_pi05/`.
