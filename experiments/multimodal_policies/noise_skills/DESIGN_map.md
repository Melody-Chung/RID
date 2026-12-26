# `noise_skills` (map): at a decision point, does the noise say which gap the policy takes, and is that the same noise at every state? (D3IL Avoiding)

Status: plan written 2026-12-19, before any `noise_skills` (map) run. Follows `avoiding` (same task, same policies).

## 1. Question
`avoiding` found one noise direction that moves the hand sideways at every state (cosine 0.74–0.78 between states), but a 2-sigma
push moved it under 1 cm per re-plan. `noise_skills` (map) asks the question of `flow_inversion` / `direction_templates` for whole routes: right after the hand has passed a
row, sample many noises, see through which gap of the **next** row each one leads, and look at where those noises lie.
- **Q1**: does the noise of that one chunk (5 executed steps) decide the gap, or do later re-plans decide it?
- **Q2**: do the noises of the gaps separate (PCA, classification), and along which direction?
- **Q3**: is the direction shared: fitted on some states, does it predict the gap at other states, rows and trainings?
If yes, `noise_skills` steers with that fixed noise vector against a fixed residual.

## 2. Setup
| item | value |
|---|---|
| Policies | `avoiding`'s flow policies after 2,000 steps, 3 seeds (`runs/multimodal_policies/avoiding/models/flow_s{0,1,2}_k2.pt`); no new training |
| Decision point | the step at which the hand first reaches the previous row's y (row 1: the start pose); the policy re-plans exactly there |
| States | row 1: the start (1 state); rows 2 and 3: 6 states each per policy, taken from the policy's own successful episodes, spread over the routes taken so far |
| Noises | the same 128 noises (16 × 2 numbers each) at every state and policy |
| `one` | the sampled noise is used for the first chunk only (5 steps); later chunks use one fixed ordinary noise stream |
| `held` | the same sampled noise is used at every re-plan until the next row is passed |
| `later` | 32 of the noises × 4 different later streams, first chunk only: how much do later re-plans change the outcome? |
| Outcome | gap of the next row (index along x: up / middle / down in the figures), x where the hand crosses that row, collision, goal reached |

About 15,000 episodes in the simulator; no steering, no residual.

## 3. Measures
- Second way: 1 − share of the most frequent gap over the 128 noises, per state.
- Share of the first noise: variance of the crossing x between first noises / total (`later` episodes).
- Per state: direction b_s = cov(noise, crossing x); cross-validated R² of crossing x from the noise; cross-validated accuracy of the gap from the noise against always guessing the most frequent gap.
- Shared direction: mean of the unit b_s of the **other** states of the row (row 1: of rows 2–3), and of other rows. On the held-out state: correlation of the projection with the crossing x; gap shift (gap − the state's most frequent gap) by projection bin.
- Cosines of b_s between states, rows and trainings; with `avoiding`'s open-loop direction; with "x entry of every noise row" (nothing fitted).
- Figures: PCA of the raw noise coloured by gap (control: N(0, I) has no preferred axis, so this should show nothing), the same noises along the shared direction, and the paths coloured by gap.

## 4. Decision rule (fixed before the run), per row, `held` unless `one` also passes
`noise_skills` uses a shared noise vector at a row if, on held-out states, mean over seeds:
1. correlation of projection and crossing x ≥ 0.5, and
2. among noises with projection ≥ +1.5 sigma or ≤ −1.5 sigma, the gap moves at least one gap in the pushed direction in ≥ 60 % (states where a gap exists on that side), and
3. their collision rate is at most 10 points above that of all noises.
A row that fails is reported as "no shared control noise here"; the fallback for it is a training that keeps the modes apart (e.g. Immiscible Diffusion Policy).

## 5. Steps
| step | what | done when |
|---|---|---|
| S1 | `collect.py`, smoke: 1 policy, 2 states per row, 8 noises | the intervention state differs by < 2 mm between the episodes of one state |
| S2 | full run, 3 policies | — |
| S3 | `analyze.py` → `runs/multimodal_policies/noise_skills/map/report`, export, section in the README | |

## 6. Caveats
- A small state-input policy, 2,000 training steps, one task; 13 states per policy.
- ±1.5 sigma holds about 13 % of 128 noises: the tails are thin per state and are pooled over states.
- The outcome of a sampled noise is not yet a steering result: `noise_skills` has to set the noise on purpose.

## 7. `noise_skills` (sketch, only if `noise_skills` (map) passes)
Same decision points. Arms, one fixed setting each, chosen once on calibration episodes and used at every state:
policy alone · fresh noise · **control noise** (the map's shared vector, fixed strength) · random direction of the same size ·
**fixed residual** (the same Δx added to each of the 5 executed steps, the same at every state) · residual of the same displacement as the control noise.
Main metric: next gap in the commanded direction taken, no collision, goal reached. Reference only: `avoiding`'s feedback controller.
