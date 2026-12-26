# Which choices are left in the noise?

If a policy knows several ways to act, the noise decides which one it takes. After fine-tuning few such choices are left: ordinary noise explains 1–2 % of the action variance on trained tasks,
and never changes which object is picked first. Where a choice exists, it is fixed by the noise from the start and can be read and flipped with a linear direction.

## Experiments

| Experiment | Question | Answer |
|---|---|---|
| [`primitives`](primitives) | Are primitives written in the noise? | No. At 96 % of the states all of pi0's samples carry the same primitive (approach, descend, grasp, lift …); the noise mostly sets how far the hand goes along the same motion. |
| [`noise_diversity`](noise_diversity) | How diverse is the noise, and does fine-tuning narrow it? | pi0.5-DROID is the most diverse of the fine-tuned models (a real choice at 28 % of the states, pi0-LIBERO 11 %), and the pi0.5 **base** model is far wider than its fine-tuned version: hand spread 2.74 cm against 0.73 cm on the same frames. Noise outside the usual range gives jerky motion, not new behaviour. |
| [`variance_share`](variance_share) | How much of the action does ordinary noise decide? | On trained tasks 1–2 % of the action variance: for sampled noise the fine-tuned models act as a function of the observation. A push chosen on purpose (8–10 sigma) still moves pi0's hand by 4 cm. |
| [`subtask_order`](subtask_order) | Does the noise ever change the order of sub-tasks? | No. On LIBERO-10 tasks whose goal leaves the order open, pi0 and pi0.5 start with the same object at every one of 120 start states each. The demonstrations of the two-moka-pot task also always start with the same pot (50 of 50). |
| [`mode_commitment`](mode_commitment) | When does a flow policy commit to a mode? | At the noise itself. A linear probe reads the mode from the noise with AUC 0.91 / 0.97 / 0.89 (pi0.5-DROID / pi0-DROID / pi0-LIBERO), there is no later step at which the choice is made, and a 1-sigma push along the probe direction flips the mode every time, more naturally than the same change added to the action. |

## What the experiments say together

- **Fine-tuning narrows the noise.** Hand spread over random noises on the same DROID frames: 2.74 cm for the pi0.5 base model, 0.73 cm after fine-tuning ([noise_diversity](noise_diversity)).
- **What is left is mostly “how far”, not “what”**: one primitive per state at 96 % of the states ([primitives](primitives)), one sub-task order at 120 of 120 start states ([subtask_order](subtask_order)),
  1.4 % (pi0) and 2.2 % (pi0.5) of the action variance on trained tasks ([variance_share](variance_share)).
- **Where two modes exist, the noise selects them linearly**, with AUC 0.89–0.97 ([mode_commitment](mode_commitment)). This corrects the first reading in `noise_diversity`, which had only 32 samples per state.
- A chosen push far outside the usual range still moves the hand by several centimetres. “The noise decides little” is a statement about ordinary noise.

See [multimodal_policies](../multimodal_policies) for policies trained on data that really has several ways.
