# How much could choosing the noise fix?

**In short.** On one task everything (10/10 against 2/10 for pi0 alone), on the other nothing (0/10). Choosing among residuals of the same spread does nearly as well (8/10): the gain comes from looking ahead, not from the noise.

## Run

```bash
bash experiments/planner_steering/oracle_selection/run.sh
```

## Question

Every noise method so far was compared with a residual or a cheap best-of-N, never with the **best that
choosing among pi0's own noises can do**. An oracle that tries each candidate noise in the simulator before committing
measures that room. It is not a method (it uses simulator state and looks ahead); it bounds every noise-space selector
(templates, truncated sampling, probe directions, a learned noise actor). If the oracle cannot fix pi0's failures, no
noise-space selector can.

## Design

([DESIGN](DESIGN.md); pi0-LIBERO, closed loop)
- At every 8-step chunk: snapshot the simulator; decode K = 8 candidate noises from N(0, I); for each candidate run
  its 8 steps, then pi0 alone for 24 more steps (the same continuation noise for every candidate), and score the end
  state; restore and execute the best candidate's 8 steps.
- Score from simulator ground truth:
  - task success at look-ahead step j → 1000 − j;
  - holding (`truncated_noise` definition) → 100 − the object's horizontal distance to the container (cm);
  - otherwise → −(distance from the hand to 3 cm above the object, cm) − 5 × (cm the object was knocked).
- Arms:
  - **pi0 alone**;
  - **any of 8 pi0 runs**: 8 pi0-alone episodes per initial state with different noise streams; needs no score;
  - **oracle over noise**: as above;
  - **oracle over residuals** (control): candidate 0 is pi0's chunk; the other 7 add a constant random residual whose
    spread matches the noise candidates' at the same state (xyz, and the gripper flip rate);
  - **oracle, no look-ahead**: scores only the candidate's own 8 steps (task 46 only).
- libero_90 tasks 46 and 58, initial states (seeds) 100–109, max 400 steps.
- Implementation: 8 simulator workers replay every committed chunk, so they stay in the same state; worker k tries
  candidate k from its own snapshot.
- Sanity:
  - same noise → same action (difference 0); the batched decoder matches the backend exactly;
  - snapshot replay is exact (0), and the workers' hand positions never differ (0 m);
  - the oracle with K = 1 and no look-ahead reproduces pi0 alone exactly (0 m);
  - the executed noise stays typical in every arm (|z|²/n 0.99–1.00).
- The run was paused at 44 of 70 groups to free the GPU, then resumed (finished (arm, seed) groups are skipped).

## Results

(success of 10 initial states per task)

| Arm | Task 46 | Task 58 | Pooled |
|---|---:|---:|---:|
| pi0 alone | 2/10 | 0/10 | 2/20 |
| Any of 8 pi0 runs | 6/10 | 0/10 | 6/20 |
| Oracle, no look-ahead | 5/10 | — | — |
| **Oracle over noise** | **10/10** | 0/10 | **10/20** |
| Oracle over residuals | 8/10 | 0/10 | 8/20 |

Decision rule: **room from search, not from noise** (both oracles ≥ pi0 + 6 of 20, and within 3 of each other).

- **Task 46: pi0's failures are selection failures.** The oracle over noise solves all 10 initial states. That includes
  3 states where none of 8 pi0 runs succeeds (seeds 100, 104, 105). It holds the object in all 10 episodes, first at a
  median of step 96 (pi0 alone: 3 of 10, median step 264).
- **But the noise is not what makes it work.** Choosing among residuals of the same spread solves 8/10. It loses seeds
  105 and 106, which is within noise at this n. Without the look-ahead the noise oracle drops to 5/10.
- **The choices are small**: the oracle overrides pi0's own draw in 85 % of chunks, but the median gain per choice is
  0.5 cm, and only 2 % of choices reach a later stage (grasp, success) than pi0's own draw would.

  | Phase before the choice | Chunks (noise) | Overrides pi0's draw, noise · residuals | Reaches a later stage, noise · residuals | Median gain (cm), noise · residuals |
  |---|---:|---|---|---|
  | Far from the object | 533 | 0.88 · 0.94 | 0.00 · 0.00 | 0.56 · 0.41 |
  | Within 10 cm of the object | 128 | 0.87 · 0.92 | 0.07 · 0.03 | 0.50 · 0.42 |
  | Holding | 68 | 0.62 · 0.62 | 0.13 · 0.10 | 0.08 · 0.11 |

- **Task 58: no room at all.** No arm succeeds. Even with the oracle the hand never comes within 14 cm of the ketchup
  horizontally (median over episodes; pi0 alone 18 cm). pi0 heads for another spot, and none of its samples, nor
  small residuals, go to the ketchup. `vlm_planner`'s planner commands solved this task (3/3).

<p><img src="../../../results/planner_steering/oracle_selection/fig_success.png" width="80%" alt="oracle_selection success per arm"></p>

*Success per arm and task, with counts. The no-look-ahead oracle ran on task 46 only, so it has no pooled bar.*

<p><img src="../../../results/planner_steering/oracle_selection/fig_choice.png" width="80%" alt="oracle_selection how often the oracle's choice matters"></p>

*Left: how often the oracle overrides candidate 0 (pi0's own draw, or the unmodified chunk). Right: how often the
best candidate reaches a later stage (holding, success) than candidate 0, by phase.*

## Conclusion

- Where pi0 roughly goes the right way (task 46), its failures are fixable by choosing better chunks, and a
  look-ahead selector captures all of that room (2/10 → 10/10).
- **Choosing among residuals captures nearly the same room** (8/10). The value is in the look-ahead search, and
  noise is only one way to propose candidates. This matches `vlm_planner` and `truncated_noise`: in motion, noise steering is a residual
  in other coordinates.
- Where pi0 goes the wrong way (task 58), no local choice helps; it needs a target from outside (a planner).
- So there is no case for more noise-specific search (a noise-energy budget, beam search over noise). What could
  follow is a deployable selector that replaces the simulator look-ahead with a learned value of a chunk, and that is
  a question about search, not about noise.

## Caveats

- The oracle is a lower bound on the true room: K = 8, one continuation sample per candidate, a hand-written score,
  a 24-step look-ahead.
- The residual control matches the noise candidates' spread in xyz and the gripper, not in rotation.
- 10 initial states per task; 10 vs 8 is within noise; two pick-and-place tasks.
- About 6 minutes per oracle episode (8 candidates × 32 simulated steps per chunk).

Files: [summary.md](../../../results/planner_steering/oracle_selection/summary.md), [summary.json](../../../results/planner_steering/oracle_selection/summary.json). Code:
`experiments/planner_steering/oracle_selection/` (`run_oracle.py`, `analyze.py`, `run.sh`).
