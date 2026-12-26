# Policies whose data really has several ways

Here the choice exists: small flow policies trained on Push-T and D3IL Avoiding, and a pi0.5 fine-tuned on Avoiding. The noise selects among the ways the policy still offers, gently and with few collisions. A residual follows the command more often.

## Experiments

| Experiment | Question | Answer |
|---|---|---|
| [`pusht`](pusht) | Push-T: a policy whose data really has two ways | While the policy still has both ways (early in training) the noise selects one in 0.97 of the cases, but the best residual does so in 0.99; the noise keeps the action more natural. After full training the second way is gone and the noise push does nothing. |
| [`avoiding`](avoiding) | D3IL Avoiding: obstacles between the ways | Even where a jump between two routes hits an obstacle, the best residual reaches the commanded gap and the goal more often (0.59) than the noise (0.20). The noise crashes less (0.08 against 0.40), mostly because it leaves the route unchanged. |
| [`noise_skills`](noise_skills) | Stored noise skills | The noise at a decision point carries the direction, and the same direction in independently trained policies. Stored as reusable “noise skills” it ties a held residual (0.46 against 0.44), collides less, and loses to a residual on the first 5 steps (0.59). |
| [`unreliable_commander`](unreliable_commander) | A commander that is sometimes wrong | Not safer through the noise by the preset rule: 0.87 against 0.83 (difference −2 to +10 points) with degraded information, and the policy alone reaches 0.93. |
| [`avoiding_pi05`](avoiding_pi05) | A pi0.5 fine-tuned on Avoiding | The fine-tuned pi0.5 keeps several routes, and the side it takes can be read from the recovered noise (0.91), even with a direction learned at other states. It is one graded sideways offset, not two separate noise clusters. |

## What the experiments say together

| Setting | Through the noise | Added to the action | Experiment |
|---|---|---|---|
| Push-T, select one of two ways (early checkpoint) | 0.97, natural actions | **0.99**, less natural actions | [pusht](pusht) |
| Avoiding, reach the neighbouring gap and the goal | 0.20, crashes 0.08 | **0.59**, crashes 0.40 | [avoiding](avoiding) |
| Avoiding, stored skills against a residual on the first 5 steps | 0.46 | **0.59** | [noise_skills](noise_skills) |
| Avoiding, a VLM with degraded information | 0.87 | 0.83 (policy alone: **0.93**) | [unreliable_commander](unreliable_commander) |

- **The ways disappear with training.** On Push-T, states with both ways fall from 71 % early in training to 1 % at the end, although the data is 50/50 ([pusht](pusht)).
- **The limit of the noise is what the policy still offers.** A push cannot create a route the policy no longer takes ([noise_skills](noise_skills)).
- **Being gentle is not the same as being safer**: with a commander that is sometimes wrong, the preset rule for “safer through the noise” is not met ([unreliable_commander](unreliable_commander)).
