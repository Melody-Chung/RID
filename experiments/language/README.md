# Can words choose the behaviour instead?

Hardly. Changing the prompt moves the hand by millimetres, asking for a side grasp never gives one (0 of 240), and the object noun reaches the action only through the image tokens of a few late layers.

## Experiments

| Experiment | Question | Answer |
|---|---|---|
| [`prompt_steering`](prompt_steering) | Steering with words, and inverting a planner's correction | Changing the prompt moves the hand by a few millimetres and swapping the object noun hardly changes where pi0 goes. A correction can be reproduced through noise, but only with noise far from ordinary. |
| [`grasp_words`](grasp_words) | Does “grasp it from the side” change the grasp? | No: 0 side grasps in 240 episodes, on seen and unseen tasks, pi0 and pi0.5. Side words change the action no more than unrelated words. |
| [`noun_routing`](noun_routing) | Where is the object noun lost between prompt and action? | The noun never reaches the action directly: 91–95 % of its effect goes through the image tokens of a few late layers. pi0.5 ties the noun to the object it names, pi0 does not. |

## What the experiments say together

- **pi0 mostly ignores the object noun**; pi0.5 ties it to the named object ([noun_routing](noun_routing)).
- **Words cannot select a behaviour the data does not have**: there are no side grasps to ask for ([grasp_words](grasp_words)). The noise cannot either ([policy_modes](../policy_modes)).
- A push, in contrast, moves the hand by centimetres. This is why the planner in [planner_steering](../planner_steering) sends offsets and not new prompts.

Related work on the noun route: WriteBack (arXiv 2612.14234) reports a closely related finding.
