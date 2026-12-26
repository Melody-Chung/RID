# `avoiding_pi05` (inversion): is the noise recovered by inversion regular when the policy has several modes? (D3IL Avoiding)

Written 2026-12-23, before any run. Follow-up of `avoiding_pi05` (pi0.5 on D3IL), `avoiding` (shared direction) and `noise_skills` (map) (sampled noise at decision points).

## Question
On LIBERO, inverted action edits give regular noise: 14 directions told apart in 96 % of the cases, noise dim d ↔ action dim d (`direction_templates`). LIBERO policies have one mode per state, so that says nothing about
*choices*. Here the data really has two ways at one state. If a "go left" and a "go right" action are inverted at the same observation, do the noises lie in two fixed places, and are those the same places at other states?

Known already: ordinary **sampled** noise decides the side at row 1 along one shared direction (`noise_skills`, map); inverted **edits** (± x, ± y) of small policies are told apart (`avoiding`, result 4). New here: inverted **demonstrations** of
the two ways, and a **VLA** (pi0.5) that has the modes.

## Data
D3IL Avoiding, 96 human demonstrations, all from one start pose, 24 routes evenly. Decision points per demonstration: row 1 = the start (one observation, 48 demos go left, 48 right), rows 2 and 3 = the step at which the
hand passes the row before. Side = sign of the hand's x motion from the decision point to the crossing of the row. The side is visible in the demo's own chunk (AUC from its x motion 0.97–1.00 for 10–16 steps).
The demos are replayed in the simulator to get the camera images. The policies were trained on these demos (for pi0.5: presumably, its training set is not published).

| policy | what | modes |
|---|---|---|
| `pi05` | pi0.5 fine-tuned on D3IL Avoiding by a third party (`avoiding_pi05`), chunk 10 | 75 % of the states split in two; succeeds alone in only 22 % (input format partly guessed) |
| `k2` | `avoiding`'s small state policies at 2,000 steps, 3 seeds, chunk 16 | several routes, success 0.91 |
| `k40` | the same at 40,000 steps, 3 seeds | second way only at row 1, success 1.00 |

## Steps
1. `demo_states.py`: replay, images, chunks, sides. Done when the replayed positions agree with the recorded ones and the start image equals `avoiding_pi05`'s.
2. `invert_pi05.py`, `invert_small.py`: per state, invert the demo chunk, 8 own chunks and 4 edits of one own chunk (± x, ± y, 0.25 in normalised units, every row); decode everything again; decode the same 128 ordinary
   noises at every state; decode at rows 2 and 3 the noises of 8 left and 8 right demos inverted at the start (**swap**).
   Smoke first (3 states): same noise → same action, agreement with OpenPI's sampler, round-trip error.
3. `analyze.py` → `runs/multimodal_policies/avoiding_pi05/inversion/report`.

## Measures (action dims of the noise only; the 30 padded dims of pi0.5 are copied from an own chunk)
- **Round trip**: |decoded − asked| / |asked|. States with an error above 0.2 are dropped and counted.
- **Size**: |z|²/n of the inverted demos (ordinary noise 1), of own chunks inverted, and of a wrong chunk (the demo chunk of another row).
- **M1, one state**: at the start, side read from the inverted noise, nearest class mean, leave one demo out (chance 0.50; permutation p).
- **M2, across states**: direction w = mean noise (right) − mean noise (left), fitted on the other two rows; AUC of the projection for the side at the held-out row.
- **M3, cause**: swap. Share of chunks going right with the noise of right demos minus the same with left demos, at states of rows 2 and 3 (nothing inverted there). Relative to the state's own median motion.
- **M4, same as sampled noise?** cos between w and the direction cov(noise, x motion) of the 128 ordinary noises.
- **M5, edits**: 4 directions told apart at held-out demos; share of the noise change on the matching dim (`direction_templates`'s measures; pi0-LIBERO 96 % of 14 directions, 88 % on x).
- **Shape**: x motion against the projection on w at the start: a straight line (noise = an offset) or a step between two groups (noise = a choice)? Reported as R² of a line against R² of a step function (two levels).

## Decision rule (per policy, small policies: mean of 3 seeds)
"The recovered noise is regular" if M1 ≥ 0.80 with permutation p < 0.01, **and** M2 ≥ 0.75 as a mean over the three rows, **and** M3 ≥ 0.30.
If only M1 holds: regular at one state, not shared between states. If none: not regular. The rest is descriptive.

## Caveats
One task with a 2-d action. pi0.5's input format is guessed and it often fails alone. The demos are training data of the policies. Open loop: closed-loop use of such noise is `avoiding` and `noise_skills`.
