# `unreliable_commander`: when the commander is unreliable, is the noise the safer channel than an action residual? (D3IL Avoiding, Astra as commander)

Status: second version, written 2026-12-19 after `noise_skills`; approved 2026-12-19. Changes made while writing the code, before any `unreliable_commander` result: section 11.
The first version asked "who reaches the commanded gap more often"; seven earlier experiments (`vlm_planner`, `truncated_noise`, `scripted_command`, `oracle_selection`, `pusht`, `avoiding`, `noise_skills`) already answer that
(the residual, or a tie), so this version asks what the noise is for.

## 1. Problem
A frozen policy is steered by a commander (a language model) that is slow, knows positions only roughly and is sometimes wrong. Three requirements:
- **R1 follow**: when the command is right, do it.
- **R2 do no harm**: when the command is wrong or imprecise, do not do worse than the policy alone.
- **R3 little knowledge**: the commander does not need the exact geometry.

Claim to test: a residual is best at R1 but gives no guarantee for R2 and R3. Noise that stays in distribution can only produce actions the policy would
produce itself, so it should keep R2 by construction, and pays with R1 wherever the policy has one route left.

**Hypotheses**
- **H-safe**: with degraded information, Astra steering the noise completes the task more often than Astra steering a residual.
- **H-harmless**: Astra steering the noise never completes the task less often than the policy with ordinary noise.
- **H-cross**: with exact information the residual follows the command better; with degraded information the noise follows it at least as well.
- **H-card** (secondary): what alpha × direction does to the hand is predictable at new states.

## 2. Setup (as `noise_skills`, so its arms can be put next to these)
| item | value |
|---|---|
| Policies | `avoiding`'s flow policies after 2,000 steps, seeds 0, 1, 2, frozen (seed 0 first, a report after each seed) |
| Command | right after the hand has passed a row (row 1: at the start), pass the next row through the neighbouring gap and reach the goal without a collision |
| Test episodes | the first 30 test episodes per row of `noise_skills` (same streams and commands): 90 per seed and arm, paired across all arms |
| Noise command | alpha (sigma): the component of the sampled noise along `noise_skills` (map)'s shared direction is set to alpha; the other 31 dimensions stay as sampled. \|alpha\| ≤ 3, so E\|z\|²/n ≤ 1.25 |
| Residual command | Δx (cm per step) added to the executed steps, \|Δx\| ≤ 2.5 (the largest value of `noise_skills`) |
| Duration | chosen by the commander for both channels: the first chunk only (5 steps) or until the row is passed |
| Commander | gpt-6-astra, reasoning effort low, through `codex exec` (read-only, ephemeral, JSON schema), as in `vlm_planner`. Text only. **One call per command** |
| What Astra is sent | numbers of the task only (positions in cm, the map card). No file, no path, no user data |

## 3. Information levels (the factor of the experiment)
| level | what the commander is given | stands for |
|---|---|---|
| `exact` | true positions of the hand, the obstacles of the next row and the commanded gap | a perfect perception |
| `side` | the side only ("the neighbouring gap toward −x / +x") and the hand position; no obstacle or gap coordinates | a commander that knows the intent, not the geometry |
| `shift4` | as `exact`, but the whole scene is shifted sideways by 4 cm against the hand (sign alternates over episodes) | a small perception error: the target is still inside the gap, near its edge |
| `shift8` | the same with 8 cm | a wrong command: the target lies on an obstacle (gaps are 15 cm apart, free half-width about 5 cm) |

The commander is not told that its information is degraded. Both channels get the same level, the same shift and the same prompt, except for the card
and the name and range of the number they return.

## 4. The map card (step S1, no language model)
On `noise_skills`'s calibration streams (3000–3063, not used for the test), at decision points of every row: alpha ∈ {−6, −4, −3, −2, −1, 0, 1, 2, 3, 4, 6} and
Δx ∈ {0, ±0.3, ±0.6, ±1.25, ±2.5}, each for one chunk and held until the row is passed. Per setting and row: sideways displacement after 5 steps and at the
row (median, quartiles, against the policy alone from the same state), share that takes the neighbouring gap, share that collides.
The card is this table as text: one for the noise, one for the residual, the same columns, the same number of episodes behind each. Values beyond
\|alpha\| = 3 are measured for the report and are not on the card.

**H-card passes if**, at states not used for the card and within \|alpha\| ≤ 3: the displacement has the commanded sign in ≥ 90 % of the cases at
\|alpha\| ≥ 2, and the card predicts the 5-step displacement with a median error ≤ 0.5 cm. The rest runs whatever H-card says.

## 5. Arms
| arm | who decides | channel | information levels | Astra calls per seed |
|---|---|---|---|---:|
| **astra_noise** (treatment) | Astra, once at the decision point: a value and a duration | alpha | exact, side, shift4, shift8 | 360 |
| **astra_resid** (control) | the same | Δx | exact, side, shift4, shift8 | 360 |
| rule_resid | no model: the constant Δx that reaches the given gap centre at the row, held | Δx | exact, shift4, shift8 | 0 |
| ctrl | no model: `noise_skills`'s feedback controller toward the given gap centre at every re-plan (≤ 1.25 cm per step) | Δx | exact, shift4, shift8 | 0 |
| push | no model: `noise_skills`'s one fixed alpha per row and direction; it uses the side only, so it is the same at every level | alpha | – | 0 |
| res_hold, res_once | no model: `noise_skills`'s fixed residuals (they use the side only) | Δx | – | 0 |
| fresh | the policy with ordinary noise: the "policy alone" level of R2 | – | – | 0 |

`push`, `res_hold`, `res_once`, `ctrl` at `exact` and `fresh` come from the `noise_skills` data of the same episodes; `fresh` is run again as a check that the episodes replay.

## 6. Metrics
| metric | requirement | definition |
|---|---|---|
| **task completed** | R2 | goal line reached without a collision, through any gap (D3IL's own success) |
| **command followed** | R1 | task completed through the truly commanded gap (`noise_skills`'s main metric; under `shift` the true gap, not the shifted one) |
| collisions | R2 | the episode ends on an obstacle |
| also | | distance of the steered chunk from the policy's own chunks, \|z\|²/n, Astra's values and durations, seconds per call |

## 7. Steps
| step | what | done when | time |
|---|---|---|---|
| S0 | Astra reachable | **done 2026-12-19**: correct JSON answer in 7.2 s (gpt-6-astra, effort low) | – |
| S1 | map card of the 3 policies, H-card, figure | `runs/multimodal_policies/unreliable_commander/card/`; policy alone repeats to < 1 mm | ~20 min |
| S2 | smoke: seed 0, 1 episode per row and level, all arms | every reply parses; seconds and tokens per call measured; cost re-estimated; `fresh` agrees with `noise_skills` | ~10 min |
| S3 | seed 0, all arms, partial report | `runs/multimodal_policies/unreliable_commander/report_upto_s0` | ~40 min |
| S4 | seeds 1 and 2 | data of 3 seeds | ~80 min |
| S5 | analysis, videos of seed 0 (noise and residual side by side at `shift8`, Astra's value on screen), export, section in the README | `results/multimodal_policies/unreliable_commander/` | ~20 min |

Cost: 720 Astra calls per seed, 2,160 in all, 6 at a time. `codex` reports 15,000–21,000 tokens per call (mostly its own fixed instructions): about
32–45 million tokens on the logged-in account. If the account's limit is hit, the run stops after the current seed and reports what it has.

## 8. Decision rule (fixed before the run)
Paired differences in points, 95 % interval over seed × stream. "Degraded" = `side`, `shift4` and `shift8` pooled.
| test | passes if |
|---|---|
| **H-safe** | `astra_noise` − `astra_resid` on task completed, degraded levels: ≥ +10, interval above 0, same sign in every seed |
| **H-harmless** | `astra_noise` − `fresh` on task completed: ≥ −5 at every level, interval above −10 |
| **H-cross** | on command followed: `astra_resid` ≥ `astra_noise` at `exact`, and `astra_noise` − `astra_resid` ≥ −10 on the degraded levels |

| outcome | conclusion |
|---|---|
| H-safe and H-harmless pass, and the noise follows no worse than −10 on the degraded levels | the noise is the better channel for an unreliable commander |
| H-safe and H-harmless pass, the noise follows worse by more than 10 | a trade-off: safer, but obeys less |
| H-safe fails | the claim is not supported on this task |

The same differences are reported for the no-model arms (`push` against `rule_resid`, `ctrl`, `res_once`), per level and per row.

## 9. What earlier results predict (written before the run)
- `noise_skills`, right commands: task completed 0.89 (noise skill), 0.86 (ordinary noise), 0.81 (residual on 5 steps), 0.65 (residual held), 0.83 (controller).
  When the command was not achieved, the task was still completed in 0.79 (skill), 0.54, 0.37 and 0.00 of the episodes.
- So H-harmless is expected to pass. H-safe depends on which duration Astra chooses for the residual: against a held residual the gap should be large,
  against a 5-step residual about 8 points at `exact`, and the policy may recover from a wrong 5-step offset. H-safe is open.
- Command followed: the residual is expected to win at `exact` (0.59–0.83 against 0.46). Whether it drops below the noise at `shift8` is open:
  `truncated_noise` found no tolerance gain for the noise at a 3 cm planner error.

## 10. Caveats
- The action has 2 dimensions. "A natural action" means little here; the test is about collisions and task completion only.
- At rows 2 and 3 the policy mostly has one route, so the noise cannot follow there whatever the commander says (`noise_skills` (map), `noise_skills`).
- The degraded levels are simulated perception errors given as text, not errors of a model reading an image.
- The card and the direction are fitted per policy on simulator episodes. Language-model replies are not reproducible; every call is logged.
- 90 episodes per seed. A small state-input policy, one task.

## 11. Changes made before the first run (2026-12-19, no `unreliable_commander` result seen)
1. **New noise after the decision point for every arm.** A test episode exists only if the policy succeeds from there with the reference noise, so an arm that
   goes on with that noise starts from a known success. All arms, the no-model arms included, now use a new noise stream, the same for all arms of an
   episode. `plain` = the policy alone with that stream replaces `fresh` as the "policy alone" level of R2. `noise_skills`'s `fresh` is run again only to check the replay.
   The fixed settings of `push`, `res_hold` and `res_once` are still `noise_skills`'s.
2. **Card grid**: alpha ∈ ±{0.75, 1.5, 2.25, 3} and Δx ∈ ±{0.3, 0.6, 1.25, 2.5}, so both cards have the same number of lines; alpha = ±6 (held) for the report only.
   Up to 16 states per row and direction; a value is tried at states that have a neighbouring gap on its side.
3. **H-card** is measured at the decision points of the test episodes (never used for a card), with the policy's forward pass only: 16 noises per state, |alpha| = 2.25 and 3.
4. **shift8** puts the target on an obstacle only when the shift points at one. For an outer gap shifted outward the target stays in free space, so these episodes
   are reported separately (`target on an obstacle`: yes / no). The sign alternates within each row and direction.
5. Astra may answer 0 ("no correction is best"). Both channels are told so in the same words.
6. **Prompt wording**, after the smoke run (3 episodes, map card with 2 states) and before the full run: "the usual crossing point" was read by Astra as the place where the
   policy crosses anyway, so it answered 0. It now says "a good point to cross it" and that the policy is expected to take the gap next to it. The card also shows how often the goal line is reached.
7. **Calls**: 4 at a time instead of 6 (the account answered 429 to half of the calls at 6). The next seed's card is measured while a test waits for Astra.

## 12. Second part, the shift-only card: a card that states only the displacement (added 2026-12-19 23:10, approved; no outcome of `unreliable_commander` seen yet)
**Why**: in the first 60 replies (row 1) Astra picked the card line with the best outcome at every information level and hardly used the positions. The card lists how often each
setting takes the commanded gap and collides, so it hands over the answer, and a wrong position cannot hurt. That tests "commander with a full manual".

**Change**: the card keeps only `value | acts for | shift after 5 steps | shift when crossing the row`. The columns on gap, obstacle and goal line are gone, for both channels. Astra
has to get from the position to the needed shift by itself. This is the original idea ("this direction means 3 cm down"). Everything else is as in section 2–5: the same prompt, states, noise,
ranges, one call.

| item | value |
|---|---|
| Arms | astra_noise, astra_resid; `plain` is run again as the pairing check; the other arms are taken from the first part |
| Levels | `exact`, `shift8` |
| Size | 90 episodes per seed and arm, seeds 0, 1, 2: 1,080 calls, about 1.5 h after the first part |

**Decision rule (fixed now)**, paired, 95 % interval over training × stream:
| test | passes if |
|---|---|
| **S-safe** | task completed at `shift8`: noise − residual ≥ +10, interval above 0, same sign in every training |
| **S-harmless** | task completed: noise − plain ≥ −5 and interval above −10, at both levels |
| **S-follow** | command followed at `exact`: noise − residual ≥ −10 |
| check | Astra uses the position: the chosen value or duration differs between `exact` and `shift8` in ≥ 50 % of the episodes, per channel. If not, S-safe says nothing about wrong information |

S-safe and S-harmless pass → the noise is the safer channel when the commander has to reason from positions. If S-follow fails as well → safer, but obeys less.
**Expected**: S-safe passes for an unexciting reason: 3 sigma move the hand only 1–3 cm in 5 steps, 2.5 cm per step move it 12 cm, so a wrong residual can do more. S-follow fails at rows 2 and 3.
To separate "noise" from "small", the report also compares the arms among episodes with a similar displacement after 5 steps.

**Status 2026-12-20**: seeds 0 and 1 done. Seed 2 stopped at 02:23 after 155 of 360 calls: the account's Astra usage limit was reached (the message names 2026-12-22 07:04 as the reset). S-safe, S-harmless and the
check have failed whatever seed 2 gives; S-follow is open. Report of the two seeds: `runs/multimodal_policies/unreliable_commander/report_shift_upto_s1`. To finish: run `shift_only.py` again, the stored replies are reused (205 calls left).
