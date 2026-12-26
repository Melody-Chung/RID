# A planner steers the frozen policy

A vision-language model looks at the scene and says how the motion should change. The same command enters through the noise or is added to the action. Both rescue unseen tasks, and neither is ahead.

## Experiments

| Experiment | Question | Answer |
|---|---|---|
| [`vlm_planner`](vlm_planner) | A VLM planner steers pi0 through the noise mapper | A planner that writes short commands solves an unseen task that pi0 alone solves in 11 of 50 starts: **50/50 through the noise, 49/50 with the same offset added to the action**. Over four tasks neither route is ahead. |
| [`truncated_noise`](truncated_noise) | One planner call, then noise drawn toward the target | It works (pi0 alone 2/20, steered 9–10/20, with ordinary-looking noise and about two planner calls), but a constant residual of the same strength does as well and faster (11/20). |
| [`oracle_selection`](oracle_selection) | How much could choosing the noise fix? | On one task everything (10/10 against 2/10 for pi0 alone), on the other nothing (0/10). Choosing among residuals of the same spread does nearly as well (8/10): the gain comes from looking ahead, not from the noise. |

## What the experiments say together

| Setting | pi0 alone | Through the noise | Added to the action |
|---|---:|---:|---:|
| Live VLM, two unseen tasks, 100 start states ([vlm_planner](vlm_planner)) | 11 | **95** | 94 |
| Live VLM, two seen tasks, 100 start states ([vlm_planner](vlm_planner)) | **100** | 94 | 87 |
| One planner call per episode, 20 start states ([truncated_noise](truncated_noise)) | 2 | 9–10 | 11 |
| Oracle choice among random candidates, task 46, 10 start states ([oracle_selection](oracle_selection)) | 2 | 10 | 8 |
| The same on task 58 | 0 | 0 | 0 |

- What helps is the information of the planner (or of looking ahead), not the noise space.
- On tasks the policy already knows, both kinds of steering can hurt. The bowl task (LIBERO-Goal) was stopped after 30 starts at 28 / 12 / 15 and is not in the table.
