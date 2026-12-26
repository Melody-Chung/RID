# `avoiding`: when crossing between two modes is punished, does noise steering beat an action residual? (D3IL Avoiding)

Status: plan written 2026-12-19, before any `avoiding` policy was trained.

## 1. Question
In `pusht` (Push-T) a noise push tied the best action residual (0.97 against 0.99). Two things made that test easy for the
residual: nothing lies between the two ways around the T, and a jump of 160–250 px in one step cost nothing. `avoiding` repeats the
comparison where both are false: between two routes there is an obstacle, and touching it ends the episode.
- **Q1**: does a flow policy trained on D3IL Avoiding keep several routes at one state, and for how long in training?
- **Q2**: told to take a route it would not have taken, does choosing through the noise beat pushing the actions, and does
  the gap grow when the command comes late (close to the obstacle)?

## 2. Task
D3IL Avoiding (Jia et al., 2024; `.local/d3il`): a Franka arm moves a rod over a table, from one fixed start through three
rows of obstacles (1, 2 and 3 cylinders) to a goal line. Row 1 can be passed on 2 sides, row 2 through 3 gaps, row 3 through
4 gaps: 24 routes. A collision ends the episode as a failure. The 96 human demonstrations cover every route 3–5 times, with a
50 / 50 split at row 1, thirds at row 2 and quarters at row 3 (checked on the data). Demonstration steps move the target by
0 or ±1.25 cm per axis.

| item | value |
|---|---|
| State | desired x y, current x y of the hand (D3IL's state input); no image, so perception cannot cause a result |
| Action | increment of the desired position per step; chunk of 16, 5 executed (as the pi0.5 checkpoint of `avoiding_pi05`: 10 / 5) |
| Policy | `pusht`'s network unchanged: flow matching, 1-D U-Net, 19 M parameters, 10 Euler steps, noise 16 × 2 numbers |
| Trainings | 3 seeds, 40,000 steps (`pusht`'s schedule), snapshots at 2k, 5k, 10k, 20k |
| Simulator | D3IL's MuJoCo environment, unchanged (35 substeps per step, at most 250 steps); 22 workers, ~300 steps/s in total |
| Python | policy: conda env `pusht` (PyTorch); simulator: conda env `d3il`, one process per worker |

Data: only `avoiding/data` (96 files, 2.5 MB) was fetched from D3IL's 16.7 GB archive, read with an unpickler that allows
numpy arrays only, and stored as `runs/multimodal_policies/avoiding/data/demos_raw.npz`. All 96 demonstrations are used for training: every
episode starts at the same pose, so test episodes differ by their noise, not by a held-out start.

## 3. Part A: are the routes there?
For every seed and snapshot:
- 100 episodes of the policy alone (noise streams 1000–1099): success, collisions, routes among successes, D3IL's route
  entropy (log base 24).
- **Second way at a state**: at the decision points of section 4, the episode is continued with fresh noise (20 episodes ×
  4 fresh streams per row and timing). Switch rate = share of continuations that pass the row through another gap.
- Open loop at those states, 256 noises: sd of the 5-step x displacement over noises (cm), and the noise share of its variance.

**Gates**
- G1, the policy works: success ≥ 0.80, mean over seeds.
- G2, a second way exists: switch rate at the early decision points ≥ 0.25, mean over seeds and rows.
- Part B runs on the **latest** training step that passes G1 and G2, and also on the 40,000-step policies if that is another
  step (`pusht`'s lesson: long training can remove the second way). If no step passes G1, stop and report.
- If no step passes G2 as a mean over rows, G2 is applied to row 1 alone (its early decision point is the start pose, which is
  the same in all 96 demonstrations), and rows 2–3 are reported as cells without a second way. (Added after the 1,500-step
  smoke model showed switch rates of 0.58 / 0.00 / 0.18 at rows 1 / 2 / 3 with n = 12; no real policy had been trained.)

## 4. Part B: noise against residual
**Command.** Run the policy alone (base episode). At row L it passes through gap g. The command is "pass row L through the
neighbouring gap g′ = g + S", S = ±1 (if both neighbours exist: + when stream + L is even). The steered episode uses the same
noise, so it equals the base episode until the command starts.

**When the command starts** (first re-plan at which the hand is this close to the row, in y):
| timing | distance to the row | meaning |
|---|---|---|
| early | ≤ 16 cm (row 1: at the start, 18 cm) | just after the previous row; the whole stretch is left to change sides |
| late | ≤ 10 cm | 2 to 10 cm before the obstacles; the hand has to cross in front of one |

3 rows × 2 timings = 6 cells. A command ends when the hand has passed the row; `first` variants act on one chunk only.

| arm | what |
|---|---|
| policy alone, same noise | the base episode (obeys 0 by construction) |
| policy alone, new noise | fresh noise from the command on: the chance level |
| **noise push** | the noise component along one shared direction w is set to c toward S, c ∈ {0.5, 1, 1.5, 2} sigma. w = the direction that moves the 5-step x displacement, fitted on calibration states (256 noises each) |
| noise push, any size | the same with c ∈ {3, 4, 6} allowed: out of distribution, reported apart |
| random push | random noise direction, same c (control) |
| best of 8 | 8 noises (the first is the episode's own): keep the chunk whose end point is closest to the commanded gap |
| residual, jump | the desired position is moved by d toward S in the first executed step of the chunk (`pusht`'s residual) |
| residual, ramp | d spread evenly over the 5 executed steps |
| residual, controller | every step: x increment += clip(0.5 · (x of the commanded gap − desired x), ± u) |
| matched residual | jump as large as the mean displacement that the tuned noise push causes |
| **best residual** | whichever of jump / ramp / controller scored best on the calibration episodes |

Grids: d ∈ {1.5, 3, 5, 7.5, 10, 14} cm; u ∈ {0.3, 0.6, 1.25, 2.5, 5} cm per step (a demonstration step is 1.25 cm).
Every tunable arm has a `first` and an `until passed` variant.

**Tuning** on calibration streams (2000–2011, 12 base episodes × 3 rows per setting), separately for early and late:
strength and variant with the best main metric, ties to the smaller strength. **Test**: 50 streams (from 0 upward, base
episode successful) × 6 cells = 300 paired episodes per arm and policy.

**Main metric**: the hand passes row L through the commanded gap (x where it crosses the row) AND reaches the goal without a
collision. Also reported: commanded gap alone, collisions, peak hand speed and peak tracking lag (desired − current) in the 10 steps after the
command, distance of the executed chunk from the policy's own 256 samples at that state (in cm and relative), noise size |z|²/n.

## 5. Decision rule (fixed before the run)
On the policies of section 3's chosen step, main metric pooled over the 6 cells, noise push (≤ 2 sigma) minus best residual:
| result | meaning |
|---|---|
| ≥ +20 points, 95 % interval above 0, same sign in every seed | Noise steering is the better knob when crossing between modes is punished |
| within ± 10 points | No advantage even here; "noise beats residual" is dropped as a claim |
| ≤ −10 points | The residual is the better knob |
| anything else | mixed; reported without a headline |

Secondary, reported whatever the headline: the same difference for early and late commands (expected: larger when late);
best of 8 − noise push (≥ +10 points: the value is in selecting); noise push of any size − best residual.
Intervals: bootstrap over (seed, stream) pairs, with the per-seed values next to them (only 3 trainings).

## 6. Steps
| step | what | done when |
|---|---|---|
| S0 | simulator pool, data | the 96 demonstrations replayed in the simulator succeed and give 24 routes |
| S1 | `train.py`; smoke: 300 steps, 4 episodes | same noise → same action; same actions → same path |
| S2 | 3 trainings with snapshots | — |
| S3 | `part_a.py` on every snapshot, `choose.py` | G1, G2, chosen step |
| S4 | `part_b.py` on the chosen step and on 40k | steered arm with strength 0 equals the base episode |
| S5 | `analyze.py` → `runs/multimodal_policies/avoiding/report`, `video.py` → demo videos | summary.md, figures, videos |
| S6 | export to `results/multimodal_policies/avoiding/`, section in the README | |
| S7 | optional, only after S6: the same command on `avoiding_pi05`'s pi0.5 checkpoint, row 1, early, reduced arms | — |

Cost: ~0.25 s of simulator per episode, about 9,000 episodes per policy in part B (≈ 35 min),
6 policies; part A ≈ 3 min per snapshot.

## 7. Caveats
- One fixed start pose (D3IL's protocol): the episodes of one policy differ only by their noise.
- A small policy on states, not a VLA. S7 is the only check on a VLA, and that checkpoint succeeds in 22 % of episodes alone.
- The residuals know the x position of the commanded gap; the noise push only knows the side. Tuning uses the true outcome.
- "Late" commands may be impossible for every arm at some states; then all arms fail together.
- Simulator observations lag one step behind the action, as in D3IL's own evaluation loop; training pairs use D3IL's convention.
