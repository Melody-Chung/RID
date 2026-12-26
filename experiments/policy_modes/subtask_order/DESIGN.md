# `subtask_order` (step 0): does pi0 vary the order of sub-tasks? Task-level modes on order-free libero_10 tasks

## Question
Every "mode" measured so far was local, the next 8 steps (`primitives`, `noise_diversity`, `droid_inversion`, `decision_points`, `mode_commitment`). Task-level multimodality, such as
**which object pi0 picks first** when the goal does not fix an order, was never measured: all earlier tasks had one
object. It matters for the noise question for two reasons:
- an order choice is made once, early, and the scene then carries it forward, so `droid_inversion`'s problem (a mode does not
  survive through a reused noise) does not apply;
- choosing "the other object first" among pi0's samples needs only a label, while a residual has to know where the
  other object is.

But `oracle_selection` showed that selection helps only if the alternative is already among pi0's samples. LIBERO has about 50
human demonstrations per task; if they mostly used one order, pi0 will too, and there is nothing to select.
**Step 0 measures only that**: how often pi0 (and pi0.5) alone take each order.

## Tasks (libero_10, all in pi0-LIBERO's training data `physical-intelligence/libero`)
| id | task | movable objects (named first → second) | goal |
|---|---|---|---|
| 0 | put both the alphabet soup and the tomato sauce in the basket | soup, tomato sauce | unordered conjunction |
| 1 | put both the cream cheese box and the butter in the basket | cream cheese, butter | unordered |
| 7 | put both the alphabet soup and the cream cheese box in the basket | soup, cream cheese | unordered |
| 8 | put both moka pots on the stove | moka pot 1, moka pot 2 (identical) | unordered (+ stove on) |
| 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | white mug, yellow-white mug | unordered, but the sentence names an order |
| 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | white mug, pudding | unordered, sentence order |

## Design
- pi0 alone, re-planning every 8 steps from fresh N(0, I) noise, as in `vlm_planner` to `oracle_selection`. Max 520 steps (OpenPI's libero_10
  setting).
- 20 initial states per task (seeds 100–119 = LIBERO init states 0–19) × 8 noise streams (stream s =
  `default_rng(1000·seed + s)`), run in parallel by 8 simulator workers with one batched decode per chunk (the `oracle_selection`
  `pass8` machinery). 6 tasks × 160 = 960 episodes.
- Second model, after pi0: pi0.5-LIBERO on the same tasks, states and streams (`noise_diversity`: pi0.5 is the more diverse model
  on DROID). Same 8-step re-planning (OpenPI's own LIBERO client re-plans pi0.5 every 5 steps; not matched here).
- Per chunk, per stream: hand position and every movable object's position (simulator ground truth).

## Metrics
- **First lift**: the first movable object raised > 3 cm above its start height (the pick that sets the order).
  Episodes that lift nothing are counted separately.
- First approach: the first movable object the hand comes within 5 cm of (horizontally) while still above it, to read
  the intent when the pick fails.
- Per initial state: counts of each first-lifted object over the 8 streams; **both orders** = at least one stream for
  each object; **minority share** = the rarer object's share among streams with a first lift.
- Per task: share of initial states with both orders, and with a minority share ≥ 2/8; pooled first-lift distribution;
  share following the sentence order; task success.
- Sanity: same noise → same action; batched decoder vs single; workers identical after reset; seed 0 GIFs.

## Decision rule (pi0; pi0.5 reported alongside)
- **Continue to step 1** (select the order) for a task if ≥ 25 % of its initial states show both orders with a minority
  share ≥ 2/8.
- **Stop** if, pooled over the tasks, ≤ 10 % of initial states show both orders: pi0-LIBERO has no task-level modes to
  select, and that is the result.
- In between: more streams (16) on the tasks closest to the threshold before deciding.

## Caveats
- 8 streams per state can miss a rare order (a 10 % order is missed at a given state 43 % of the time); the per-task
  pooled share is the more stable number.
- "Order" is read from the first lift, not from the first object placed; a pick that is dropped still counts.
- Initial states 0–19 only; no visual or position perturbation.
- The moka pots are identical, so their "order" is a spatial choice (which pot), not an object choice.
