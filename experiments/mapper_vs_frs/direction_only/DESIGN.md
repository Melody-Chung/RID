# `direction_only`: Steering with a direction only (no positions, no controller), pi0-LIBERO

## Question
In `retarget_rl` / `hybrid_gripper` every arm had a controller that knew the target's and the hand's xy and computed, per chunk, how much
to push (u = remaining distance / reach). With it, the plain action residual (no RL) was best (`hybrid_gripper`: 122/150).

Here the planner (standing in for Astra looking at the image) gives **only a direction**, e.g. "+y" or "−x +y",
once per episode: no distance, no hand or target coordinates, so no controller. How much to push, and when to stop,
is unknown. **Which route then works: moving the noise centre, the shifted-centre DSRL, or residual RL?**
Three arms, plus the controls that `hybrid_gripper` showed are needed (the same push without RL).

## Setting (`retarget_rl` step 1, so numbers are comparable)
- libero_90 task 46 ("pick up the alphabet soup ..."). Target: one of the other objects (cream cheese / ketchup /
  tomato sauce). Success = that object lifted > 3 cm. pi0 alone: 0/30.
- Direction command: the target's xy minus the instructed object's xy at the start (pi0 heads for the instructed
  object), reduced to ±x / ±y / diagonals (an axis is kept if its component is > 0.4 of the length), unit length.
  On task 46: cream cheese ≈ "−x +y" (≈ 31 cm from pi0's grasp), ketchup ≈ "−x" (≈ 29 cm), tomato sauce ≈ "−y"
  (≈ 5 cm). Same words, very different distances: the planner does not know them.
- Push along the command: u = s · direction (action units per step), the same every chunk; s is a fixed guess.
  - noise route: the `vlm_planner` mapper's push for u (open loop, `delta`), added to the noise of every chunk;
  - action route: u added to the x / y actions.
- Steering stops at pi0's first gripper close; pi0 runs alone afterwards (64 steps), as in `retarget_rl`.

## Arms
| arm | what | trained |
|---|---|---|
| `pi0` | no steering | – |
| `centre_only` s = 0.25 / 0.5 / 1.0 | noise centre moved by the push for u | no |
| `residual` s = 0.25 / 0.5 / 1.0 | u added to the actions (control from `hybrid_gripper`) | no |
| **`shift_dsrl`** (s = 0.5) | z = z0 + push(u) + 1.0 · a(o) on noise dims 0–6 (`retarget_rl`'s range) | SAC, 800 episodes |
| **`residual_rl`** (s = 0.5) | base + u + 0.13 · a(o) (`retarget_rl`'s matched range) | SAC, 800 episodes |

The RL actor sees **no positions**: only the command (2 numbers), the strength s, the chunk counter and the gripper
opening (the rest of `retarget_rl`'s 15 features are set to 0). Reward: **sparse**, +10 when the named object is lifted,
0 otherwise (`retarget_rl` also paid the per-chunk progress toward the target, which needs the target position).
Training: seeds 100–129, random target, 800 episodes, 400 warm-up transitions, as `retarget_rl`.

## Data
- Evaluation: seeds 140–169 × 3 targets = 90 episodes per arm, the same (seed, target, noise stream) for every arm:
  paired. 140–149 is `retarget_rl`'s evaluation set.
- RL arms: evaluated every 200 training episodes on the 30 episodes of seeds 140–149, then on all 90 at the end.

## Metrics
Named lift (Wilson 95 % CI), by target; close xy error to the target; typicality |z|²/n on the 7 action dims
(1 ± 0.05 for N(0, I)); paired McNemar between arms.

## Decision rule
- Without positions, does RL add anything? `shift_dsrl` vs `centre_only` (s = 0.5) and `residual_rl` vs `residual`
  (s = 0.5), paired, p < 0.05.
- Noise vs action without a controller: best noise arm vs best action arm, paired.

## Caveats
- One fixed guess s for the RL arms. The actor's range (±1 noise ≈ ±0.13 action units) cannot cancel the push, so the
  RL can tune the push but cannot stop it; stopping is left to pi0's own close. A wider range is a follow-up.
- One RL seed per arm. Same scene as the training task (task 46).
