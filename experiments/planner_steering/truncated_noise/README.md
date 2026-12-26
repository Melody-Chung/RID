# One planner call, then noise drawn toward the target

**In short.** It works (pi0 alone 2/20, steered 9–10/20, with ordinary-looking noise and about two planner calls), but a constant residual of the same strength does as well and faster (11/20).

## Run

```bash
bash experiments/planner_steering/truncated_noise/run.sh
```

## Question

`decision_points` found that a small noise push is enough to flip pi0's gripper decisions while keeping its actions
its own. Here the planner gives only a **target position, once per sub-goal**. Until the hand is near the target, every
chunk's noise is drawn from N(0, I) **restricted to the half-space z·v ≥ c** (v = our map's noise direction toward the
target, recomputed each chunk from target − hand without a new call). The noise stays typical and pi0 makes all
its own decisions (grasp, release). Does this complete tasks pi0 fails alone? Does it beat a residual of the same
average strength, or a full residual controller? Is it more tolerant of a wrong target?

## Design

([DESIGN](DESIGN.md); pi0-LIBERO; oracle planner = true object / container position + error)
- **S1, offline**: the 517 `jacobian` states (saved observations); target = object + 3 cm, or the container + 16 cm when
  holding. c ∈ {plain, 2, 3, 4, 5}, 16 samples per state. Measured: 8-step progress toward the target relative to
  plain samples, whether the sample is one of pi0's own actions (nearest-sample test as in `decision_points`), and |z|²/n. The
  matched residual strength = the median free-space progress at c = 4 (1.30 cm per 8 steps).
- **S3, closed loop**: libero_90 task 46 (alphabet soup → basket) and task 58 (ketchup → tray), seeds 100–109; planner
  error 0 or 3 cm (horizontal, random direction, the same draw across arms); max 400 steps; 200 episodes.
- Arms:
  - **pi0 alone**;
  - **truncated noise**: c = 4, noise rows 0–9, dims 0–2;
  - **matched residual**: a constant 1.30 cm per 8 steps toward the target;
  - **full residual**: the `vlm_planner` oracle P-controller on top of pi0;
  - **best of 4**: 4 plain samples, keep the one with the most predicted progress.
- The gripper is always pi0's own. Sub-goal logic is the same for all arms:
  - Steer until within 2 cm horizontally and 2.5 cm vertically of the object target (3 cm and 4 cm for the
    container), then let pi0 run alone; steering resumes if the hand drifts more than 5 cm away.
  - "Holding" = object within 6 cm of the hand and lifted more than 3 cm.
  - No grasp or release within 48 free steps, or a drop, triggers a new planner call (at most 6).
- The run was interrupted by a reboot after 132 episodes. The remaining 68 were resumed from the same per-episode
  seeds.

## Results

S1 (517 states; 8-step progress over plain samples · share on pi0's own distribution · |z|²/n, prior 1 ± 0.076):

| Group | plain | c = 2 | c = 3 | **c = 4** | c = 5 |
|---|---|---|---|---|---|
| Free space (380) | 0 · 0.94 · 1.00 | +0.71 · 0.81 · 1.01 | +0.98 · 0.65 · 1.03 | **+1.30 · 0.45 · 1.05** | +1.62 · 0.30 · 1.07 |
| Decision points (38) | 0 · 0.94 · 0.99 | +1.08 · 0.90 · 1.02 | +1.31 · 0.87 · 1.03 | **+1.91 · 0.77 · 1.04** | +2.32 · 0.66 · 1.08 |
| Holding (105) | 0 · 0.94 · 1.00 | +0.53 · 0.82 · 1.01 | +0.78 · 0.64 · 1.03 | +1.02 · 0.43 · 1.05 | +1.34 · 0.26 · 1.07 |

Closed loop (success of 10 per task, of 20 for both; median steps of the successes; planner calls per episode):

| Arm | task 46, 0 / 3 cm | task 58, 0 / 3 cm | **both, 0 / 3 cm** | steps to success, both | calls, both |
|---|---:|---:|---:|---:|---:|
| pi0 alone | 2 / 2 | 0 / 0 | 2 / 2 | 252 / 252 | 0 |
| Truncated noise | 7 / **8** | 2 / 2 | 9 / 10 | 200 / 240 | 2.1 / 1.6 |
| Matched residual | 7 / 7 | 4 / 4 | **11 / 11** | 192 / 160 | 2.1 / 2.2 |
| Full residual | 0 / 0 | **6 / 5** | 6 / 5 | 168 / 184 | 3.1 / 3.1 |
| Best of 4 | 4 / 2 | 0 / 0 | 4 / 2 | 320 / 252 | 1.4 / 1.4 |

- **Truncated noise works**: pi0 alone 2/20 → 9–10/20 with 1.6–2.1 planner calls per episode. The executed noise
  stays typical (|z|²/n 1.04, inside the prior band 1 ± 0.076; the residual arms 0.99).
- **A constant residual of the same strength does as well** (11/20 at both error levels) and finishes sooner
  (median 160–192 steps vs 200–240).
- **First hold (paired by seed, both arms held)**: there is no consistent difference.
  - 0 cm error: 7 pairs, both medians 128; the noise was earlier in 2 and later in 5.
  - 3 cm error: 8 pairs, 60 vs 104; earlier in 4 and later in 3.
  - The unpaired medians (60 vs 120 at 3 cm) mix task 46's early holds with task 58's late ones.
- **Planner error**: a 3 cm error does not hurt either gentle arm (noise 9 → 10, residual 11 → 11). Both give pi0 a
  bias, not a position, and the grasp is pi0's own.
- **Full residual**: it pushes the hand to the target regardless of pi0, so in task 46 it drives into the basket
  (moved 38–43 cm, 0/10). In task 58 it is the best arm (5–6/10).
- **Best of 4**: picking the sample with the most predicted progress barely helps (2–4/20). In free space pi0's
  samples hardly differ (`primitives`: 96 % carry the same primitive).

<p><img src="../../../results/planner_steering/truncated_noise/fig_closed.png" width="100%" alt="truncated_noise closed-loop success and first hold"></p>

## Conclusion

- **In-distribution steering with one planner call per sub-goal works**: it more than quadruples pi0's success on
  two unseen tasks, with typical noise and pi0 making all the grasp / release decisions.
- **It does not beat a residual of the same strength.** In free-space motion the truncated sample is a residual
  written in noise coordinates (conclusion 2), so the gentle residual matches it and is exact and cheaper.
  `decision_points`'s gripper advantage cannot show here because only the motion dims (0–2) were biased. `scripted_command` tests the gripper
  directly.
- **Gentle beats strong for the motion part**: the matched residual (1.3 cm per 8 steps) beats the full controller
  overall (22 vs 11 of 40), because it leaves pi0 room to avoid contact. A planner should ask for a small bias, not
  a position.

## Caveats

- Oracle targets, not an LLM; the error is a constant horizontal offset; two tasks, 10 seeds; differences of 1–2
  episodes are within noise.
- The hold detector (object within 6 cm of the hand) missed the grasp in 5 of 23 task-58 successes, because the
  ketchup bottle is held high.
  - In those 5 episodes the arm kept steering toward the pick-up target while pi0 carried the bottle to the tray: 2 of
    the noise arm's 4 task-58 successes and 3 of the matched residual's 8.
  - Their "first hold" is missing.
- c = 4 was not varied in closed loop.

Files: [summary.md](../../../results/planner_steering/truncated_noise/summary.md), [calibration](../../../results/planner_steering/truncated_noise/calib_summary.md), [summary.json](../../../results/planner_steering/truncated_noise/summary.json).
Code: `experiments/planner_steering/truncated_noise/` (`calib.py`, `closed.py`, `analyze.py`, `run.sh`).
