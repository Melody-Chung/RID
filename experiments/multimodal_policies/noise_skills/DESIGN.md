# `noise_skills`: a library of noise skills against a fixed action residual (D3IL Avoiding)

Status: plan written 2026-12-19, while `noise_skills` (map) was still collecting and before any `noise_skills` run. Runs whatever `noise_skills` (map) says, because a
negative `noise_skills` (map) (one sampled noise hardly decides the gap) does not exclude that a refined noise distribution does.

## 1. Question
Idea: collect the noises that lead to one behaviour ("one gap up", "one gap down"), store their mean and standard deviation,
and draw from that distribution whenever the behaviour is wanted, at any state.
- **Q1**: does such a noise skill make the policy take the neighbouring gap and still reach the goal, at states it was not built on?
- **Q2**: is it better than the same fixed action residual applied at every state? Does the residual crash more?
- **Q3**: is one skill per direction enough for all rows?

## 2. Setup
| item | value |
|---|---|
| Policies | `avoiding`'s flow policies after 2,000 steps, seeds 0, 1, 2 (run in that order; a report after each seed) |
| Decision point | the step at which the hand passes the previous row (row 1: the start); the policy re-plans exactly there |
| Command | pass the next row through the neighbouring gap (up = −x, down = +x; if both exist they alternate over episodes) and reach the goal without a collision |
| Reference episode | the policy re-planned at the same point with ordinary noise; it has to succeed; its gap defines "neighbouring" |
| Protocols | **held**: the steering acts on every re-plan until the row is passed (main). `once`: only on the first chunk (5 steps) |
| Streams | skill statistics: `noise_skills` (map)'s states (0–59); calibration: 3000–3063; test: 1000–1063. No overlap |

## 3. Noise skills, one per row and direction (6)
1. `skill_b4`: mean and sd (per noise entry, 16 × 2) of `noise_skills` (map)'s `held` noises that went the wanted way and reached the goal, shrunk toward N(0, I) with a weight of 8 samples.
2. `skill`: 3 rounds of refinement from there on calibration states. Each round draws 40 noises, tries each at 4 states, keeps the 10
   whose crossing is closest to the commanded gap (collision = worst), and moves mean and sd 70 % of the way to theirs.
   sd is at least 0.4 per entry. The mean is shortened if E|z|²/n would exceed 1.25 (1 sd of an ordinary noise).
3. `skill_all`: one skill per direction, from the kept noises of all three rows.
A steered episode draws **one** noise from the skill and holds it.

## 4. Arms (one fixed setting per row and direction, set on calibration episodes)
| arm | what |
|---|---|
| alone | reference episode (0 by construction) |
| fresh | one ordinary noise, held: the chance level |
| skill_b4, **skill**, skill_all | section 3 |
| skill_once | `skill`, first chunk only |
| push | `noise_skills` (map)'s shared direction: noise component along it set to c ∈ {1, 2, 3} sigma, held |
| random | `skill` with its mean turned to a random direction, held |
| **res_hold** | the same Δx added to every executed step until the row is passed, Δx ∈ {0.15, 0.3, 0.6, 0.9, 1.25, 1.75, 2.5} cm |
| res_once | the same Δx on the 5 steps of the first chunk, Δx ∈ {0.3, 0.6, 1.25, 2, 2.75, 3.5} cm |
| res_match | held Δx equal to the mean first-chunk displacement that `skill` causes |
| ctrl | reference only: `avoiding`'s feedback controller toward the commanded gap (≤ 1.25 cm per step); it knows the gap position |

Test: 50 episodes per row = 150 paired episodes per arm and seed.

## 5. Decision rule (fixed before the run), main metric = commanded gap and goal reached without a collision, `skill` − `res_hold`, all rows
| result | meaning |
|---|---|
| ≥ +20 points, 95 % interval above 0, same sign in every seed | noise skills are the better fixed command |
| within ± 10 points | no advantage in success; look at collisions and naturalness |
| ≤ −10 points | the fixed residual is better |
| else | mixed |

A skill "works" on a row if its main metric is ≥ 0.60 and at least 20 points above `fresh`.
Also reported: collisions, collisions among episodes that do not get there, distance of the first steered chunk from 256 of the policy's own chunks, peak hand speed, |z|²/n.

## 6. Caveats
- The skill gets more calibration episodes (480 per row and direction) than the residual (156); it has 64 numbers to set, the residual 1.
- Refinement uses simulator outcomes. It is a search, not a property of `noise_skills` (map)'s sampled noises; `skill_b4` is the version without it.
- The skill is fitted per policy. Small state-input policy, one task.
