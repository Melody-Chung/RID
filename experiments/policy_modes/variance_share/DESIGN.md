# `variance_share`: how concentrated is the noise → action map of LIBERO VLAs when the noise is in-distribution?

Status: done 2026-12-18 (results in `README.md`). A CPU pilot on the data of `jacobian` gave the
numbers in section 2.

## 1. Question
For ordinary noise, does a LIBERO-tuned VLA compute v(o, z), or effectively v(o)?
- **Q1 share**: how much of the action's variance comes from the noise, and how much from the observation?
- **Q2 shape**: what does the full noise → action Jacobian look like? How many directions matter, and is it the same
  map everywhere inside 2 sigma?
- **Q3 reach**: how far can the hand be moved with noise that stays inside 2 sigma, compared with the ~4 cm per chunk
  that steering needs (`noise_diversity` (base model)'s reference)?

## 2. What existing data already says (pilot)
| | pi0-LIBERO | pi0-DROID | pi0.5-DROID | pi0.5 base |
|---|---:|---:|---:|---:|
| noise share of action variance, median over action dims | 0.06 | 0.06 | 0.17 | 0.62 |
| spread: PC1 sd of the 8-step hand displacement (cm) | 0.55 | 0.52 | 0.73 | 2.74 |
| sigmas needed for 4 cm along the easiest direction | 7.2 | 7.7 | 5.5 | 1.5 |
| states where 4 cm is inside 2 sigma | 1 % | 3 % | 9 % | 77 % |
| states with two clusters beyond a Gaussian (Gaussian control) | 2.5 % (1.0 %) | 6.0 % (0 %) | 7.6 % (0 %) | 7.6 % (1.1 %) |
| variance explained by the old partial Jacobian, ‖J‖² / sample variance | 1.01 | 0.99 | 1.03 | 0.70 |

pi0-LIBERO uses the 517 `jacobian` states, the others the 184 `noise_diversity` DROID frames. Also: in libero_10 task 8 all 50
human demonstrations lift the same moka pot first, so there is no order choice in that data to learn.

So the answer for pi0-LIBERO on unseen tasks is mostly known. **What is missing, and what `variance_share` adds:**
1. **pi0.5-LIBERO**: never measured (`frs_vs_residual` and most published LIBERO noise steering use it).
2. **Observations from trained tasks**: every LIBERO state so far is from libero_90 tasks the model never saw. A critic can say
   the narrowness comes from that.
3. **The full Jacobian**: `jacobian` and `noise_diversity` pushed only noise rows 0–9 and the used dims (70 of pi0's 1600 inputs).
4. **A real "within 2 sigma" condition**, and a mode test with a Gaussian control (the 2 cm rule used so far counts
   any wide cloud as a "choice": a Gaussian with pi0.5 base's spread passes it at 95 % of states).

## 3. Setting
| item | value |
|---|---|
| Models | pi0-LIBERO (H = 50), pi0.5-LIBERO (H = 10); DROID models and pi0.5 base: existing samples only, as reference |
| States, unseen tasks | 120 of the 517 `jacobian` states (libero_90 46 / 58 / 33), evenly spaced |
| States, trained tasks | 120 new states from pi0 alone on libero_10 tasks 0, 1, 7, 8 (3 seeds each, observation saved every 8 steps); same states for both models |
| Sampler | `mode_commitment` `engine.py` (prefix cached once per state), 10 Euler steps |
| Output measured | first 8 action rows × 7 dims, and the 8-step hand displacement in cm (`vlm_planner` mapper) |

Noise conditions, same draws for every state and both models (cut to each model's H):
| name | noise | why |
|---|---|---|
| `ordinary` | z ~ N(0, I), 256 draws | what the policy sees in normal use |
| `trunc2` | each entry N(0, 1) cut to [−2, 2], 256 draws | the literal "within 2 standard deviations" |
| `push` | 8 ordinary draws with the component along one unit direction v set to c = 0, ±1, ±2, ±3, ±4 | ordinary noise gives c ~ N(0, 1), so \|c\| ≤ 2 is in-distribution; tests whether the linear prediction holds. v = the direction that moves the hand most, and the one that moves it along x |

Full Jacobian: central differences (h = 1) over all H × 32 noise entries, at 1 draw on 60 states per cell, and at 3 more
draws on 15 of them.

Not repeated: large norms (`noise_diversity`-OOD) and chunk-constant or extreme noise (a noise-type check that was not run).

## 4. Metrics
- **Noise share** per action dim: E_o[Var_z(a | o)] / Var(a), overall and inside each task; median over dims, bootstrap by
  episode.
- **Contraction**: sd of the normalized action for unit-sd noise; singular values of J; number of directions holding
  90 % of the variance; share of ‖J‖² from noise that `jacobian` did not push (later rows, padding dims).
- **One map or many**: cosine between Jacobians at different draws of one state; R² of the linear prediction.
- **Reach**: sigmas for 4 cm, share of states with 4 cm inside 2 sigma, and the measured displacement at c = ±2. From J,
  also the largest move inside a ±1.5 box (the value the DSRL repository suggests for `action_magnitude`). That box
  contains chunk-constant noise that is not typical, so it is reported apart from the 2-sigma number.
- **Modes**: share of states whose two-cluster gap exceeds the 99th percentile of Gaussians with the same covariance and n.
  Gripper splits are reported separately.

## 5. Decision rule (fixed before the run)
Per model, on both state sets:
- **Effectively v(o)**: median noise share ≤ 0.10, AND 4 cm inside 2 sigma at ≤ 10 % of states, AND motion modes
  beyond the Gaussian control at ≤ 5 % of states.
- **Noise has room**: median noise share ≥ 0.25 OR 4 cm inside 2 sigma at ≥ 50 % of states.
- Anything else: in between; report the numbers with no headline.

If the unseen and trained sets disagree, the trained set decides the claim about LIBERO fine-tuning.
pi0-LIBERO on unseen tasks already meets the first rule in the pilot (motion modes 2.5 %), so that cell is a
confirmation. The three other cells are the test.

## 6. Steps
| step | what | done when |
|---|---|---|
| S0 | `collect_obs.py`: libero_10 observations | 120 states saved, pi0 success logged |
| S1 | `collect.py`: samples, pushes, Jacobian, one file per state, resumable | smoke on 2 states per model: same noise → same action; engine = OpenPI sampler on rows 0–7 within 0.05; the Jacobian block agrees with `jacobian`'s on the same state and draw |
| S2 | full run | 4 cells × 120 states |
| S3 | `analyze.py` on CPU → `runs/policy_modes/variance_share/report/` | summary.md, summary.json, figures: share per dim, singular values, displacement vs c, reach |
| S4 | export to `results/policy_modes/variance_share/`, section in the README | |

Cost: about 1.5 h of GPU at `mode_commitment`'s measured 170 decodes/s. That speed is from a 15-step model, so pi0 (50 steps) will
be slower; the smoke run gives the real figure. If pi0's Jacobian is too slow, cut its states from 60 to 30 first.

## 7. Caveats
- Open loop: this measures how much the noise can change an action, not task success.
- A small noise share does not make noise steering fail: a push beyond 2 sigma still moves the hand (`vlm_planner`, `truncated_noise`). It
  means the control comes from atypical noise and not from choices the policy already holds.
- The noise share depends on how varied the observations are, hence the within-task version.
- The trained-task states come from pi0's own rollouts, not from the demonstrations.
- The models run in bf16, so differences below ~0.01 in normalized action are rounding.

## 8. Implementation notes (written before the results)
- The Jacobian is the exact one (reverse-mode differentiation of the 10-step sampler) instead of central differences:
  pi0 needed 48 s per draw by brute force. It was first checked against the brute-force Jacobian and against finite
  differences along random directions; the run repeats the second check on 3 states per cell.
- Actions are compared in units of the sd of the demonstrations' env actions, the same for both models. pi0's own
  normalisation is of state-relative actions, so its normalised units are not comparable with pi0.5's.
- Noise share is computed on env actions for the same reason.
- "Modes" keeps the rule of section 4 (Gaussian null per state, n = 256). 1 % of states pass by chance.
- `push` needs the Jacobian, so it runs on the 60 Jacobian states per cell, with directions taken at draw 0 and tested on
  8 other draws.

## 9. Add-on after the main run (post hoc, 2026-12-18 12:08)
The main table gives the ±1.5 box only as a linear estimate, and it looks large for pi0 (7.3 cm). `directed.py` decodes it: 30 states per
cell, 8 bases each, along the hand direction that noise moves most: ordinary values with the signs lined up, every element at
±1.5, and a push sized for 4 cm. It does not change the decision rule or the verdicts, which are about random draws and single directions.
