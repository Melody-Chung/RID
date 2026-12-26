# `truncated_noise`: One planner call, then in-distribution noise biased toward the target (closed loop, pi0-LIBERO)

## Question
`decision_points`: at grasp / no-grasp decision points a small noise push switches pi0 to its own other action, where a residual
leaves it in between; a push of norm ~2.4 along one noise direction (|z|²/n = 1.01, inside the prior band) already
flips 58 % of those decisions. `vlm_planner`: noise steering and residuals tie in closed loop, with a hint that noise reaches
the first grasp earlier (with one planner only).

Here the planner is called **once per sub-goal** and gives only a **target position**. Until the hand is near it, every
chunk's noise is drawn from N(0, I) **restricted to the half-space z·v ≥ c**, v = the noise direction that our map
assigns to "toward the target" (recomputed locally each chunk from target − hand; no new planner call). The noise stays
typical (one of ~350 action-block dims is biased), the action stays pi0's, and the push is automatically larger where
pi0 is unsure (`jacobian`: gain ×2 at decision points) and small where it is confident. Near the target pi0 runs alone
(grasp / release are its own).

Does this complete tasks pi0 fails alone, and how does it compare with a residual of the same average strength and
with a full residual controller? Is it more tolerant of a wrong target (planner error)?

## Steps
**S1 (offline, GPU, ~15 min)**: `jacobian` states (517, saved observations). Direction = toward the object of interest (+3 cm)
or, when holding, the container (+16 cm). For c ∈ {plain, 2, 3, 4, 5}: 16 truncated samples per state. Measure the
8-step hand progress along the direction relative to plain samples (cm), whether each sample is one of pi0's own actions
(nearest-sample ratio vs plain samples, as `decision_points`), and |z|²/n. Split free space vs decision points.
Output `calib.json`: the matched residual strength = the median free-space progress at c = C_MAIN (4).
Done when: progress grows with c, |z|²/n at c = 4 stays ≤ 1.076.

**S2 (closed loop, smoke)**: 1 episode per arm, task 46, 120 steps. Done when every arm runs and logs.

**S3 (closed loop, full)**: libero_90 pick-and-place tasks 46 (alphabet soup → basket) and 58 (ketchup → tray), seeds
100–109, planner error 0 and 3 cm (horizontal, random direction, seeded per episode and identical across arms, as `vlm_planner`'s
stress test). 2 × 10 × 2 × 5 arms = 200 episodes, max 400 steps.

## Arms (oracle planner = true object / container position + error; gripper always pi0's own)
| arm | steering while the hand is far from the target |
|---|---|
| `pi0` | none (pi0 alone, no planner) |
| `trunc` | noise ~ N(0, I) restricted to z·v ≥ 4 (v: our map's direction toward the target, noise rows 0–9, dims 0–2) |
| `resid_matched` | residual of fixed size along the direction = the median free-space progress of `trunc` (from S1) |
| `resid_full` | `vlm_planner` oracle residual: offset = wanted move − pi0's predicted move (capped), i.e. a P-controller on top of pi0 |
| `best4` | 4 plain samples, execute the one with the most predicted progress toward the target (4× decoding) |

Sub-goal logic (same for all steered arms): call 1 = object (+3 cm above its origin); steer until within 2 cm
horizontally and 2.5 cm vertically, then pi0 alone (steering resumes if the hand drifts > 5 cm away). Holding = object
within 6 cm of the hand and lifted > 3 cm → call 2 = container (+16 cm), arrival 3 cm / 4 cm. No grasp within 48 free
steps after arriving, no release within 48, or the object dropped → a new call (new error draw), up to 6 calls.

## Metrics
Success, steps, step of the first hold, planner calls, steered steps, |z|²/n of the executed noise, grasp error (hand −
true object, horizontal, at the first hold), container displacement.

## Decision rule
- **Noise useful** if `trunc` succeeds ≥ `resid_matched` + 3 episodes (of 20 per task × error) in either error level and
  is not worse than `resid_full` by more than 3 at 3 cm error; or reaches the first hold clearly earlier (median ≥ 15 %).
  *Implementation (2026-12-15)*: "earlier" is judged on pairs (same task, error and seed, both arms held; ≥ 5 pairs,
  paired median ≤ 85 %, earlier in > 2× as many pairs as later). The first version compared unpaired medians, which mixed
  task 46 (early holds) with task 58 (late holds) and called a 4-earlier / 3-later split "clearly earlier".
- **Too weak** if `trunc` is within 2 episodes of `pi0`: an in-distribution bias cannot redirect a confident pi0
  (noise can only select).
- **Residual suffices** otherwise.

## Caveats
Oracle positions instead of Astra; the error model is a constant horizontal offset. Two tasks. Typicality is judged on
the norm only: a 4σ shift along one direction is atypical along that direction, which pi0's decoder may or may not mind
(S1 checks the decoded actions).
