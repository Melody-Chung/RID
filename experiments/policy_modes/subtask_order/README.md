# Does the noise ever change the order of sub-tasks?

**In short.** No. On LIBERO-10 tasks whose goal leaves the order open, pi0 and pi0.5 start with the same object at every one of 120 start states each. The demonstrations of the two-moka-pot task also always start with the same pot (50 of 50).

## Run

```bash
bash experiments/policy_modes/subtask_order/run.sh
bash experiments/policy_modes/subtask_order/run_moka.sh           # demonstrations and pi0 on the two-moka-pot task
```

`run_moka.sh` needs the LIBERO-10 demonstration file ([docs/DATA.md](../../../docs/DATA.md)).

## Policies

### Question

Every "mode" measured so far was local, in the next 8 steps (`primitives`, `noise_diversity`, `droid_inversion`, `decision_points`). A task-level choice, such as
**which object to pick first** when the goal allows either, was never measured, because every earlier task had one object. It
would be the best case for noise selection: the choice is made once and the scene then carries it forward (unlike `droid_inversion`'s
modes), and choosing "the other object first" among the policy's own samples needs only a label, while a residual must know
where the other object is. `oracle_selection` showed that selection only helps if the alternative is already among the samples. This step 0
measures only that: with the scene and the prompt fixed, does the noise alone ever produce the other order?

### Design

([DESIGN](DESIGN.md); pi0-LIBERO and pi0.5-LIBERO alone, closed loop, the original prompt, no steering)
- Six libero_10 tasks (all in both models' training data) whose goal is an unordered "A and B":
  - 0: soup and tomato sauce → basket; 1: cream cheese and butter → basket; 7: soup and cream cheese → basket;
    8: both moka pots → stove (two identical pots, so the choice is which pot);
  - 4: white mug → left plate and yellow-white mug → right plate; 6: white mug → plate and pudding → right of the plate.
    The goal is unordered but the sentence names one object first.
- 20 initial states per task × 8 noise streams per state (only the noise differs), re-planning every 8 steps, max 520 steps.
  960 episodes per model.
- **First lift** = the first movable object raised more than 3 cm. An initial state shows **both orders** if at least one of its
  8 streams lifts each object first.
- Decision rule: go to step 1 (select the order) for a task where ≥ 25 % of the initial states show both orders with the rarer
  order in ≥ 2 of 8 streams; stop if ≤ 10 % of all initial states show both orders.
- Sanity: same noise → same action (difference 0); the batched decoder matches single decoding (0); the lifts are real grasps
  (checked on the first test runs: objects rise 21–24 cm with the hand within 1–3 cm).

### Results

(first lifts over 160 episodes per task; "named first" = the object the sentence names first)

| Task | Objects (named first → second) | pi0: states with both orders | pi0: first lifts | pi0.5: states with both orders | pi0.5: first lifts | Success pi0 · pi0.5 |
|---|---|---:|---|---:|---|---|
| 0 | soup → tomato sauce | 1/20 | 149 · 2 (9 no lift) | 0/20 | 158 · 0 | 0.90 · 0.94 |
| 1 | cream cheese → butter | 0/20 | 159 · 0 | 0/20 | 160 · 0 | 0.98 · 1.00 |
| 7 | soup → cream cheese | 1/20 | 158 · 2 | 0/20 | 160 · 0 | 0.97 · 0.99 |
| 4 | white mug → yellow-white mug | 0/20 | 160 · 0 | 0/20 | 160 · 0 | 0.89 · 0.97 |
| 6 | white mug → pudding | 0/20 | 160 · 0 | 0/20 | 160 · 0 | 0.79 · 0.97 |
| 8 | moka pot 1 → moka pot 2 | 0/20 | 0 · 141 (19 no lift) | 0/20 | 0 · 160 | 0.38 · 0.78 |

- **One order per task, for both models.** Decision rule: stop (pi0 2/120 states with both orders, pi0.5 0/120).
- **pi0's four "other object first" episodes are not an opening choice.** They come late (steps 296–496), after the named object's
  pick had failed. In task 7 the hand first went to the soup and then grabbed the cream cheese; all four episodes failed. pi0
  picks the other object only as a fallback.
- **The first object is always the one the sentence names first** (tasks 0, 1, 4, 6, 7: pi0 786 of 790 first lifts, pi0.5 798 of 798), including tasks
  4 and 6, where only the wording suggests an order. In task 8 both models always take moka pot 2, which starts about 20 cm closer
  to the hand.
- Whether the order comes from reading the sentence or from the demonstrations of each scene is not separated: the prompt was never
  reworded. `prompt_steering` and `noun_routing` found that pi0 barely reads object nouns, which points to the demonstrations.

<p><img src="../../../results/policy_modes/subtask_order/order/fig_orders.png" width="80%" alt="subtask_order initial states with both orders"></p>

*Share of initial states at which the 8 noise streams pick different objects first, per task and model; the dashed line is the
step-1 threshold (25 %).*

### Conclusion

- **The trained LIBERO VLAs have no task-level modes**: the scene and the prompt fix the order, and the noise never changes it.
  Like `variance_share` (the noise decides 1–2 % of the action variance on trained tasks) and `pusht` (long training removes the second mode), the
  noise has nothing here to select, so noise-based order selection cannot be tested on these models and step 1 was not run.
- The open question this leaves is whether the order can be set from outside, by rewording the prompt (for example naming the
  tomato sauce first), which would be a language result, not a noise result.

### Caveats

- 8 streams per state can miss a rare order (a 10 % order is missed at one state 43 % of the time), but pooled over 160 episodes per
  task the rarer order is below 2 % for every task and model.
- Initial states 0–19 of each task, no perturbation of the scene; order read from the first lift, not from the first object placed.
- pi0.5 re-planned every 8 steps here; OpenPI's own LIBERO client re-plans it every 5.
- About 3 GPU hours per model (8 streams per state in one batched decode).

Files: [summary.md](../../../results/policy_modes/subtask_order/order/summary.md), [summary.json](../../../results/policy_modes/subtask_order/order/summary.json). Code:
`experiments/policy_modes/subtask_order/` (`collect.py`, `analyze.py`, `run.sh`).

## Demonstrations of the two-moka-pot task

LIBERO-10 task 8 asks for both moka pots on the stove and does not say which first. The nearer (left) pot is picked first in **50 of 50** demonstrations; the lift order and the pot nearest to the first gripper close agree in all 50.
pi0, run from one fixed start with 32 different noises, also always starts with the same pot (32 of 32). The planned pi0.5 rollouts were not run. The order was already missing in the data, so there is nothing for the noise to select.

<p><img src="../../../results/policy_modes/subtask_order/moka_order/fig_order.png" width="70%" alt="Which pot the demonstrations pick first"></p>

Files: [summary.md](../../../results/policy_modes/subtask_order/moka_order/summary.md)
