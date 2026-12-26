# `retarget_rl`: Steering pi0 to a grasp point that someone else picks (noise vs residual), pi0-LIBERO

## Question
The long-term goal is a model f(o, g) that takes a grasp point g, named by a strong VLM, and returns a noise and/or a
residual for every chunk, so that pi0 moves there and grasps on its own (pi0 still decides the descent and when to
close the gripper). Before learning f, **step 0 measures how far each knob can move pi0's grasp at all**, in closed
loop, with a hand-written controller in place of f.

Requirement: **the motion only has to go in the asked direction. Out-of-distribution (OOD) noise is
allowed.** So the noise push is not limited to typical noise. How atypical it gets is recorded, not constrained.

Earlier results that set the expectation:
- `jacobian` / `variance_share`: one chunk's noise moves the action within about pi0's own spread (J ≈ Σ^{1/2}).
- `vlm_planner`: the noise mapper follows "dx+3cm" commands, but with a speed limit.
- `oracle_selection`: on task 58, pi0 heads for the wrong place, and no choice among its noises fixed it (0/10).
- `subtask_order`: pi0 almost never picks the other object first (2/120 initial states).

Step 0 asks whether a push that is repeated at every re-plan, including an OOD push, adds up to centimetres.

## Arms (one closed-loop episode per arm × target × initial state)
Every 8 executed steps, pi0 decodes a chunk from noise z0 (stream `default_rng(1000·seed)`, the same as `oracle_selection`'s
stream 0). Steering acts only on horizontal hand motion (x, y). pi0 keeps its own height, rotation and gripper.

The controller's wish for each chunk:
- e = (g − hand)_xy − (pi0's own predicted xy motion over the 8 steps), in cm;
- the per-step offset is u = e / (8 · cm per action unit), clipped to ±1 action unit (`--u-max`). The cm per action
  unit comes from the `direction_templates` direct probe, as in the `vlm_planner` mapper.

| arm | what is executed | in distribution? |
|---|---|---|
| `pi0` | pi0's chunk from z0 (no steering) | yes; the reference grasp point |
| `select16` | among z0 and 15 more N(0, I) noises, the decoded chunk whose predicted end point is closest to g | yes (typical noise only) |
| `noise_push` | z0 + Δz, where Δz is the `vlm_planner` mapper's closed-loop solve for offset u (3 secant iterations, push up to ±8 per element, x/y only, other axes free) | no: OOD allowed |
| `residual` | pi0's chunk from z0, with u added to the x/y actions (clipped to [−1, 1]) | action-space offset |

Steering stops for good at the first executed step where pi0 closes the gripper (gripper action > 0). After that,
pi0 runs alone. For offset targets the episode ends 64 steps after that first close (enough to see a lift). For the
"pi0's own object" target it runs to task success or `--max-t`.

## Targets g (per initial state, from the simulator's start positions)
- **offsets**: pi0's object of interest (the first `obj_of_interest`) at start, shifted by 2, 4 or 8 cm along +x,
  −x, +y or −y (12 targets). These measure reach in cm.
- **own**: the object itself (offset 0). Checks that steering does not hurt a grasp pi0 already makes. On task 58,
  where pi0 goes to the wrong place, it also asks whether pointing at the object fixes the failure (task success).
- **other**: every other movable object in the scene, up to 4 of them (not the container). The real use case is
  "grasp that one": success = that object is lifted > 3 cm.

## Metrics
All in cm, world frame, horizontal unless noted.
- **close point**: hand xy at the first gripper close (NaN if pi0 never closes).
  - shift along the target direction, relative to the `pi0` arm's close point at the same initial state;
  - error |close − g|.
- **hit**: close point within 2 cm of g.
- **lift**: which body (if any) rose > 3 cm within 64 steps after the close. For "other" targets, whether it was the
  named one.
- **task success** for the "own" target.
- **cost of the push**:
  - noise typicality |z|²/n over the 7 action dims (1 ± 0.05 for N(0, I); pi0's own chunk inverted ≈ 0.62);
  - residual size: mean |u| in action units.
- the steering error of each arm per chunk: predicted end point vs g.

## Tasks and initial states
- libero_90 tasks 46 (alphabet soup → basket) and 58 (ketchup → tray), initial states 100–104 (`oracle_selection` used 100–109).
- Task 33 (close the microwave) has no grasp and is left out.
- 8-step chunks, `--max-t 400`.

## Steps
- **S0 smoke** (`runs/mapper_vs_frs/retarget_rl/smoke`, task 46, 1 seed, 2 offset targets + own, `--max-t 64`). Done when:
  - the same noise gives the same action;
  - the batched decoder agrees with the backend;
  - `select16` with K = 1 equals `pi0` exactly (same hand path);
  - the mapper solve reaches its target offset in open loop (logged per chunk).
- **S1 full**: 2 tasks × 5 seeds × (1 `pi0` + 3 steered arms × (12 offsets + own + up to 4 others)). About 500
  episodes; estimated 3–5 h.
- **S2 analysis** (CPU): reach curve (median shift vs asked offset, per arm and direction), hit and lift rates,
  "own" success, "other" lift-the-named-object rate, typicality and residual size. Figure: close points over the
  scene per arm.

## Decision rule (for step 1, learning f)
- If `noise_push` hits 8 cm targets at ≥ 0.8 × the residual's hit rate, f can output noise alone. In that case, check
  whether it also grasps better (lift rate) than the residual, which is the "natural motion" argument.
- If `noise_push` saturates at ≤ 2–4 cm while `residual` reaches 8 cm, f must output a residual for reach. Noise then
  only matters if it lifts more often at the same reach.
- If `select16` already reaches most targets, the room comes from choosing among pi0's own chunks. Learning a
  typical-noise sampler p(z | o, g) is then enough.

## Caveats
- The "VLM" is the simulator's ground truth here. Perception errors are not tested.
- x/y only: targets that need a different approach height or angle (side grasps, `grasp_words`) are not covered.
- The controller is myopic (8-step prediction from the `direction_templates` calibration). A poor reach could come from the
  controller rather than the knob. The `residual` arm uses the same controller, so the comparison is fair, but
  absolute reach is a lower bound.
- 5 initial states per task: report medians with n.

## Step 0 status (2026-12-18)
Stopped after 19 episodes (task 46, seeds 100–101), in favour of step 1. Partial result
(`runs/mapper_vs_frs/retarget_rl/partial_report`):
- noise selection among 16 typical noises moves the close point by only 0.4–1.0 cm (median) for 2–8 cm asks;
- noise push and residual both reach 2–8 cm targets (median error 0.6–1.4 cm, n = 1–2 per cell);
- in the OOD region pi0 still responds: achieved / asked offset ≈ 0.96–1.05 for pushes of 2–8 per element (n = 24
  chunks). So the noise does not saturate there, and RL around a shifted centre has a signal.

# Step 1: DSRL with a shifted centre (`dsrl.py`)

## Idea
If the wanted motion can be drawn from pi0's own noise, run DSRL on the original noise. If it needs OOD noise,
first move the noise centre to that OOD point, then run DSRL around it.

z = z0 + z_c(o, g) + b · P(a),  a = SAC actor output in [−1, 1]^7.
- z0 ~ N(0, I) (pi0's own randomness).
- P broadcasts a 7-vector to every chunk row on noise dims 0–6. This is a reduced DSRL action space; `row_profile` found that
  "the same push on every row" is how pushes act.
- b = 1 (`--b`).
- z_c = the noise push the `vlm_planner` mapper's calibration assigns to the controller's wish u (step 0 controller:
  e = g − hand − pi0's predicted motion, x/y only, u = e / (8 · cm per unit), clipped to ±1).
- **Gate**:
  - if the push needed is within the actor's own range (max |push| ≤ b), z_c = 0: plain DSRL on the original noise;
  - otherwise z_c = the push (clipped to ±8): the centre moves to the OOD point and the actor works around it.
  - The share of OOD-centred chunks is logged.

## Arms (same SAC, same observation, same reward)
| arm | action → what is executed | trained |
|---|---|---|
| `pi0` | z0 | no (eval only) |
| `center_only` | z0 + z_c (actor output 0) | no (eval only) |
| `dsrl` | z0 + b · P(a): plain DSRL, no centre | yes |
| **`shift_dsrl`** | z0 + z_c + b · P(a): the proposed method | yes |
| `residual_rl` | pi0's chunk from z0, plus the controller's residual u, plus 0.3 · a (action units, 7 dims): the matched residual-RL control | yes |

## Task
- libero_90 task 46 (pi0 is told to pick up the alphabet soup). The target g is one of the **other** objects (cream
  cheese, ketchup, tomato sauce): "grasp that one", which pi0 never does on its own.
- g = the object's start x/y (simulator ground truth stands in for the VLM).
- Train initial states 100–129; eval initial states 140–149 × 3 targets = 30 episodes, deterministic actor, fixed z0
  streams.

## Episode, reward
- The actor acts once per 8-step chunk until pi0 first closes the gripper (the chunk is cut there) or 30 chunks pass.
  After that, pi0 runs alone for up to 64 steps.
- Reward per chunk: (d_before − d_after) / 10, where d is the hand–target horizontal distance in cm.
- Terminal reward: +10 if the named object is lifted > 3 cm. γ = 0.97.

## SAC
- Torch on the CPU: 2 × 256 MLPs, twin critics, automatic entropy (target −7), batch 256, lr 3e-4.
- 8 simulator workers; one batched pi0 decode per chunk (two for the centred arms).
- One gradient update per transition after 400 warm-up transitions (uniform random actions).

## Metrics
On the eval set, every `--eval-every` training episodes:
- named-object lift rate;
- close error to g;
- typicality |z|²/n;
- OOD-centred share;
- return.

Training curve = rolling named-lift rate.

## Decision rule
- `shift_dsrl` > `dsrl` on named-lift rate → moving the centre is what makes the target reachable.
- `shift_dsrl` > `center_only` → the RL adds something beyond the controller.
- `shift_dsrl` vs `residual_rl` → does working in noise space (around an OOD centre) beat working in action space
  from the same start? This is the noise-vs-residual question again, now with learning.
- Report with n = 30 eval episodes per arm and point, using binomial intervals.

## Caveats
- One task, privileged target positions, and a reduced 7-d action space (not DSRL's full noise).
- The open-loop mapper calibration sets z_c. Its state-dependence is left to the actor to correct.

## Step 1 results (2026-12-19)
Final eval, n = 30 (task 46, seeds 140–149 × 3 targets): pi0 0/30, centre only 23/30, plain DSRL 2/30, shifted-centre
DSRL 25/30, residual RL with exploration matched to the noise arm (b_res 0.13 ≈ 1/7.9 action units) 19/30 (paired on
the same 30 episodes 6 vs 0, McNemar p = 0.03; one RL seed; the residual curve went 0.73 → 0.13 → 0.63). Residual RL at
b_res 0.3 crashed at ep 600 at 3/30 (LIBERO horizon bug, fixed in `core/probe.py` `execute_traj`).

## Step 1 add-on: FRS as the centre (2026-12-20)
FRS + DSRL. Two arms, everything else as `shift_dsrl` (gate, actor inputs, SAC, reward, seeds,
eval set, rl-seed 0):
| arm | out-of-range chunk → what is executed | trained |
|---|---|---|
| `frs_center` | z_FRS (actor output 0) | no (eval only) |
| `frs_dsrl` | z_FRS + b · P(a) | yes |

- z_FRS: the reference chunk = pi0's chunk from z0 with the controller's u added on x/y (what `residual_rl` executes
  before its actor), inverted with 10-step reverse Euler; padding dims 7+ from z0 (FRS App. C).
- Chunks within the actor's range: z0 + b · P(a), as in `shift_dsrl`.
- The gate and the actor's centre feature still come from the mapper push, so the arms differ only in how the
  centre is made.
- Sanity (`sanity.json`): the FRS round trip of pi0's own chunk, and the share of an asked 0.5-unit x/y offset that
  FRS and the mapper deliver over 8 steps. Expected for FRS: ≈ 0.66 (`flow_inversion`).
- Output: `runs/mapper_vs_frs/retarget_rl/dsrl_frs`. Report with all step 1 arms: `runs/mapper_vs_frs/retarget_rl/dsrl_all_report` → `results/mapper_vs_frs/retarget_rl/dsrl/`.

## Step 1 add-on 2: the paper's FRS + DSRL (2026-12-21)
The FRS arms above get a target-aware offset u, so they are FRS on an already known chunk. The paper's FRS, with
direction-only commands, and DSRL around it are in [DESIGN_direction_commands.md](DESIGN_direction_commands.md) ("+ DSRL", `direction_commands_dsrl.py`).

# Step 2: zero-shot transfer (`transfer.py`)

## Question
Do the step-1 policies, trained on task 46 only, work on other tasks without retraining **when the grasp is one the
DSRL has seen**? (Condition set on 2026-12-19.)

## Design
- Policies loaded as trained: shifted-centre DSRL, plain DSRL (ep 800), residual RL (b_res 0.13, ep 800); plus pi0 alone
  and centre only. Deterministic actors, same controller, mapper, reward bookkeeping and noise streams as step 1.
- Tasks: libero_90 living-room scenes 1–3 (46–59): scene 1 is task 46's layout with another instruction; scenes 2–3
  have other layouts and objects (scene 3 a tray instead of the basket).
- **Covered target** (fixed before any transfer episode): the object is one of the step-1 targets (cream cheese,
  ketchup, tomato sauce), it is not the instruction's object, and its start displacement from the hand
  d0 = target xy − hand xy lies within 3 cm of the d0 of some step-1 training episode (task 46, seeds 100–129) with the
  same object. Uncovered targets (same objects, d0 farther) are run too and reported separately.
- Eval seeds 140–149 per task. Task 46 is re-run first: the loaded checkpoints must reproduce the step-1 final eval
  (same episodes).
- Metric: named lift (target object lifted > 3 cm), covered vs uncovered, per scene, Wilson 95 % intervals, plus the
  paired comparison shifted-centre DSRL vs residual RL and vs centre only on the same episodes.

## Decision rule
- Transfer holds if shifted-centre DSRL on covered targets of new tasks is within the step-1 interval (≥ 0.66) and
  beats plain DSRL and pi0.
- The RL part transfers only if shifted-centre DSRL beats centre only on covered targets (paired); otherwise what
  transfers is the mapper.

## Caveats
- Coverage looks at the start displacement only, not at the clutter around the target or pi0's own path.
- One RL seed per arm; privileged object positions stand in for the VLM.
