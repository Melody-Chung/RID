# `hybrid_gripper`: Position by action residual, gripper by noise (hybrid steering), pi0-LIBERO

## Question
In `retarget_rl`, every steered arm loses most of its failures the same way: the gripper closes within 5 cm of the named
object, but nothing is lifted. Counts over tasks 46–53, 210 episodes per arm:

| arm | lifted | closed ≤ 5 cm, nothing lifted | closed > 5 cm away |
|---|---:|---:|---:|
| centre only (noise) | 155 | 37 | 13 |
| shift DSRL (noise + RL) | 150 | 49 | 7 |
| residual RL (action) | 121 | 81 | 4 |

So the position is mostly solved, and the grasp itself, when and how pi0 closes, is the open part. `scripted_command` found that a
noise push on the gripper dim makes pi0 run **its own** grasp (descent included), which beats a gripper command from
10 cm above the object (0.70 vs 0.33). A plain gripper command was better at grasp height and for vetoing a grasp.

**Does steering the position by an action residual and the gripper through the noise beat steering both through the
noise (centre only, shift DSRL) and both through the action (xy residual, gripper command, residual RL)?**

## Setting (same as `retarget_rl` step 1 and 2)
- pi0-LIBERO, libero_90 living-room scene 1: task 46 (training task of `retarget_rl`) and tasks 47–49 (same scene,
  other instructions). Target = another object than the instructed one (cream cheese / ketchup / tomato sauce).
  Success = the named object is lifted > 3 cm.
- Re-plan every 8 steps; noise stream `default_rng(1000·seed + 10·object index)`, the same as `retarget_rl`, so the
  `centre_only` arm must reproduce `retarget_rl`'s transfer run exactly (sanity check).
- xy controller: `retarget_rl`'s wish u (per-step offset toward g, ±1 action unit, from the `direction_templates` calibration).
- Steering (xy and gripper) stops at the first executed step with a gripper close. pi0 runs alone afterwards, 64 steps
  at most, as in `retarget_rl`.

## Arms (2 position routes × 3 gripper routes, plus controls)
Position route: **N** = noise centre (`vlm_planner` mapper push for u, only when it exceeds 1 per element, as in `retarget_rl`);
**R** = u added to the x/y actions.
Gripper route, chosen per chunk from the hand's xy distance d to g at the chunk start (`--near-cm`, 2 cm):

| gripper | far (d > near) | near (d ≤ near, latched) |
|---|---|---|
| **P** (pi0) | pi0's own | pi0's own |
| **GN** (noise) | noise dim 6 pushed by −α·template ("stay open") | +α·template ("grasp now") |
| **GR** (action) | gripper action set to −1 | gripper action set to +1 |

α·template = 0.35 × 3.44 (`scripted_command`'s strength), on every row of the chunk. The gripper push enters the noise before the
xy correction is computed, so u compensates for the arm motion that the gripper push itself causes.

| arm | position | gripper | role |
|---|---|---|---|
| `centre_only` | N | P | `retarget_rl` noise-only steer (reproduction check) |
| `res_xy` | R | P | action-only steer, pi0's gripper |
| **`res_gnoise`** | R | GN | **the hybrid** |
| `res_gnoise_close` | R | GN, near push only | is the far "stay open" push needed? |
| `res_gres` | R | GR | everything through the action |
| `centre_gnoise` | N | GN | everything through the noise |
| `centre_gres` | N | GR | the other hybrid |
| `shift_dsrl`, `residual_rl` | `retarget_rl` RL checkpoints | | the best earlier noise / action results |

## Data
- Task 46: eval seeds 140–169 × 3 objects = 90 episodes per arm (140–149 = `retarget_rl`'s eval set).
- Tasks 47, 48, 49: eval seeds 140–149 × 2 objects = 20 each.
- 150 episodes per arm. All arms see the same (seed, object, noise stream): paired.

## Metrics
- named lift (Wilson 95 % CI), per task and object;
- failure type: never closed / closed > 5 cm / closed ≤ 5 cm and nothing lifted / other object lifted;
- at the first close: xy error, hand height above the object's start height (new);
- typicality |z|²/n on the 7 action dims (1 ± 0.05 for N(0, I)).

## Decision rule
The hybrid is better if `res_gnoise` beats **both** the best noise-only arm (max of `centre_only`, `centre_gnoise`,
`shift_dsrl`) and the best action-only arm (max of `res_xy`, `res_gres`, `residual_rl`) on the pooled 150 episodes,
each by a paired McNemar test p < 0.05. If `res_gres` ties it, the gain comes from gripper timing, not from the noise.

## Caveats
- The near radius and α are fixed, not tuned (one value each, `scripted_command`'s α). A sweep is a follow-up only if the hybrid
  is close.
- Same scene for all tasks (scene 1); scenes 2–3 change the furniture (see `retarget_rl` step 2).
- The RL arms are single training seeds from `retarget_rl`.
