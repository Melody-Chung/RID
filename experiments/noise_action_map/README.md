# What does a push of the noise do to the action?

In a fine-tuned flow VLA the noise works like an action offset written in another place: noise dimension *d* moves action dimension *d*, pushes add up, and the same map
holds at other states, on an unseen task, near contact, in joint space on DROID and under mild scene changes.

## Experiments

| Experiment | Question | Answer |
|---|---|---|
| [`baseline`](baseline) | Baseline success of pi0-LIBERO | The frozen policy solves the task it was trained on (100 %) and fails the unseen one (0 %), so libero_90 can be used to test steering on unseen tasks. |
| [`flow_inversion`](flow_inversion) | Flow inversion: FRS, FlowDAgger, UniSteer | FlowDAgger and UniSteer turn an action into noise and back almost without loss; FRS keeps about two thirds of the displacement. None of them recovers the noise the action came from, but the averaged edits transfer to unseen states. |
| [`direction_templates`](direction_templates) | Direction templates: what an action direction looks like in the noise | Every action dimension has its own noise dimension: the change of noise that produces a push along action dimension *d* sits in noise dimension *d*, is the same across states (96 % classification), and adds up for composite directions. |
| [`template_transfer`](template_transfer) | Steering with a template instead of an inversion | Adding a stored template to fresh noise moves the hand as asked, also on an unseen task, and pushing only the matching noise dimension works as well. Held over a whole episode, a fixed push is unreliable and does not raise success (n = 3). |
| [`chunk_horizon`](chunk_horizon) | How far along the chunk does a push last? | The displacement grows linearly with the executed steps, rows far apart can carry different directions in one chunk, and success does not depend much on how many steps are executed. |
| [`row_profile`](row_profile) | Which rows of the noise matter, and is the gain tied to uncertainty? | “The same push on every row” explains the templates (R² ≈ 0.89). The gain is not explained by how uncertain pi0 is. |
| [`jacobian`](jacobian) | The noise → action Jacobian during a task | Near-diagonal and local in time in every phase. At grasp and decision points the gain doubles and the map is less linear. The disagreement between pi0's samples only tells the phase, so it is no trigger for calling a planner. |
| [`scene_change`](scene_change) | Does the noise map survive a changed scene? | Yes, for mild changes: with darker light, a moved camera or four more objects the 14 directions are told apart in 97 % of the cases, as with the clean picture. |
| [`droid_inversion`](droid_inversion) | Flow inversion on DROID policies in joint space | Inversion is accurate on pi0.5-DROID and pi0-DROID, and a one-joint push goes to the matching noise dimension. Human demonstrations invert to noise with about twice the usual energy, and an inverted mode does not persist. |

## What the experiments say together

| Question | Number | Reference value | Experiment |
|---|---|---|---|
| How much of a push lands on the matching action dimension? | 84 % (pi0, 517 states), 90 % for x, y, z | 14 % if spread evenly over 7 dimensions | [jacobian](jacobian) |
| Is the direction the same at every state? | 96 % of 14 directions told apart | 7 % by chance | [direction_templates](direction_templates) |
| Do two pushes add up? | cosine 0.92–0.97 with the sum | 0.31–0.53 with one of the two swapped | [direction_templates](direction_templates) |
| Is an inversion needed to steer? | no: pushing only the matching dimensions hits as often as a template, cosine 0.96 with the request | 0.91 for the inverted template | [template_transfer](template_transfer) |
| Does the map survive darker light, a moved camera, more objects? | 97 % of the directions told apart | 97 % with the clean picture | [scene_change](scene_change) |
| Does inverting an action return its noise? | no: cosine about 0 with the original noise, although the action comes back with 1.2 % error | 1 if recovered | [flow_inversion](flow_inversion) |

These numbers are the basis of the noise mapper ([`rid/mapper.py`](../../rid/mapper.py)): from “2 cm further along +x” it computes a push of the noise without running the flow backward.

Not done: a check over many more tasks and policy seeds was planned and only dry-run. `jacobian` (4 tasks) and [grasp_words](../language/grasp_words) (both models) cover part of it.
