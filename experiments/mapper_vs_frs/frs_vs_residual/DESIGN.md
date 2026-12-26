# `frs_vs_residual`: Is Flow Reversal Steering more than a shrunk action residual? (pi0.5-LIBERO, closed loop)

## Question
FRS (arXiv 2606.13675) steers a frozen pi0.5 with coarse direction commands. It turns the command into a rough reference
chunk, inverts that chunk to noise with 10 reverse-Euler steps, and decodes it again. The paper reports gains in two
places: zero-shot (stage 1) and after distilling successful FRS rollouts into a noise policy (DSBC, stage 2). Its baselines
are the base policy, running the reference directly, partial noising and sample-and-rank. **It never compares against an
action residual of the same strength.**

Our earlier results give two reasons to expect most of FRS's effect to be a gentle residual:
- reverse Euler keeps only 0.656 of a displacement edit (`flow_inversion`, pi0);
- noise → action is near diagonal (`direction_templates`, `jacobian`), and a gentle constant residual matched truncated noise in closed loop
  (`truncated_noise`: 11/20 vs 9–10/20).

They also give one reason to expect a real noise-specific part. At grasp and release decisions, noise switches pi0 to its
own other action without breaking its skill, while a residual does break it (`decision_points`: 0.85 vs 0.46; `scripted_command` task 46: 49/49
vs 29/49 of the states where pi0 succeeds alone).

So: **(1) Zero-shot, how much of FRS's gain does a shrunk residual reproduce, and is the remainder at decision points?
(2) After distillation, does a noise policy (DSBC) beat a residual policy trained on the same rollouts, especially in
unfamiliar states?**

## Setup
- Policy: pi0.5-LIBERO (`.local/models/pi05-libero`, `pi05_libero` config, chunk H = 10). It was not trained on
  libero_90, which matches FRS's zero-shot setting. Execute 5 steps per chunk (openpi's LIBERO default replan) and cap
  episodes at 400 steps.
- Tasks: libero_90 pick-and-place tasks into or onto a container (basket, tray, plate, stove; ids 9, 12–14, 18, 19, 30,
  36, 46–62, 65–68, 71, 72). Caddy and shelf tasks are excluded because the oracle's "above the container" target is
  wrong for them. Stage 0 picks the task set.
- Oracle commander (stands in for FRS's VLM or human). It reads true positions. Phase "object": target = object + 8 cm
  up. Phase "container": target = container + 16 cm up (`vlm_planner` / `truncated_noise`). Every chunk it issues a **per-axis direction in
  {−1, 0, +1}** (deadband 1 cm) and a speed (coarse 0.8 cm/step, fine 0.3 cm/step within 5 cm; 1 env unit ≈ 1.0–1.2 cm/step). This is FRS's VLM output
  format. It **defers** (no command, policy alone) once the hand is inside the arrival box (3 / 3 cm for the object,
  3 / 4 cm for the container), and resumes if the hand leaves a 10 cm ball. If the policy has not grasped or released
  48 steps after arrival, it re-issues the target. **The gripper is never commanded**, as in FRS's "noise" gripper
  mode.
- Reference chunk r (FRS Sec. 4.2): take the policy's own sample a0 for this chunk. Replace translation dims 0–2 with the
  commanded velocity, converted to env units with the `vlm_planner` calibration (an env property, cm per step per unit), and
  clip to [−1, 1]. Rotation and gripper stay a0's.

## Stage 0: task selection (base rates)
Run pi0.5 alone on the candidate tasks, seeds 100–109 (LIBERO init states 0–9). **Keep up to 12 tasks with base success
≤ 50 %** (FRS used ≤ 40 %; we keep a range to test the support condition), always including 46 and 58 for comparability.
If more than 12 qualify, take 46, 58 and then a fixed-seed random draw. Done when every candidate has 10 episodes and
the task list is written to `runs/mapper_vs_frs/frs_vs_residual/stage0/tasks.json`.

**Amendment (2026-12-16, after stage 0, before any steering run).** pi0.5's base rates are bimodal (0/10 or ≥ 8/10;
task 46 is 10/10, so it is out). The ≤ 50 % tier has 10 tasks at 0/10 and two at 0.2. That leaves almost no room to see
steering *break* a skill the policy has. So a **harm tier** is added: every candidate with 0.5 < base ≤ 0.8 (tasks 12,
19, 56, 60), reported separately and pooled. Also, the holding test (object within 6 cm of the hand) never fired for mugs
or pans grasped by the handle. Holding is now: object lifted > 3 cm and within 12 cm of the hand. A drop is: no longer
holding.

**Amendment 2 (2026-12-16, after the first stage-1 task, 12).** The commander's object target (object centre + 3 cm,
arrival within 2 cm) is wrong for bowls, mugs and pans. The policy grasps them at the rim or handle, about 5 cm off
centre, so the hand never arrives and the commander keeps pulling it back to the centre. On task 12 (base 8/10) every
steering arm dropped to 0–2/10, and the first grasp came at steps 145–245 instead of 55–105. Changed, for every arm:
the object target is a hover point 8 cm above the object centre, arrival is within 3 cm horizontally and vertically,
the commander then defers (the policy descends and grasps), and it resumes only beyond 10 cm. Stage 1 was restarted
from scratch. λ is kept from the calibration, which used the old targets (it measures FRS's shrink per command, not
where the command points).

## Amendment 3 (2026-12-17, during stage 2): paper-faithful FRS and the noise mapper in FRS's role
Two facts from a verbatim re-read of FRS App. C.3–C.5, D.2–D.3, E.2.1:
- FRS's LIBERO reference is not "a0 with translation replaced". It is the commanded direction with **rotation 0 and
  gripper 0 (halfway)**, repeated over the chunk, padding 0. The full padded chunk is inverted (10 reverse-Euler steps),
  the padding noise is then replaced by N(0, I), and for DSBC / DSRL the noise is **averaged over the chunk** (one 7-D
  vector repeated on every row; "does not affect performance", "high fidelity of flow reversal is not necessary").
- FRS's LIBERO DSBC therefore outputs a 7-D noise offset shared by every row. That is exactly the form of our `vlm_planner`
  noise mapper (a push on noise dims, the same on every row, added to fresh N(0, I) noise). The mapper reaches the
  requested offset (0.97–1.00 on pi0, `vlm_planner`) where FRS keeps 0.53 (calibration above), and needs no reference chunk.

New arms (stage 1, same tasks, seeds 100–109, same noise stream, same commander and speeds as the other arms):
| arm | per commanded chunk |
|---|---|
| `frs_paper` | reference = commanded translation, rotation 0, gripper 0, padding 0; invert (10 reverse-Euler steps); average the noise dims 0–6 over the chunk rows; padding = the chunk's fresh N(0, I); decode |
| `map` | noise = the chunk's own fresh noise + a push p on dims 0–2 (same on every row). p is solved per chunk with pi0.5 forward passes (secant per axis, 4 decodes, push clipped to ±8) so the executed rows' mean translation offset matches the one `direct` asks for, (r − a0) over the executed rows. Rotation and gripper are not pushed. |
| `map_lam` | the same mapper, toward λ × that offset (λ = 0.530, the strength FRS reaches): same strength as `frs` / `blend`, so only how the noise is produced differs |

New stage-2 data (seeds 100–119, appended to `runs/mapper_vs_frs/frs_vs_residual/s2data`, old files untouched) and learners (new folders; the
existing `runs/mapper_vs_frs/frs_vs_residual/learners` is not retrained):
- `frs_paper_rec` → `dsbc_paper` (`runs/mapper_vs_frs/frs_vs_residual/learners_paper`): φ → the chunk-averaged executed noise (7-D); execute
  z = (μ(φ) + s·ε) repeated on every row (ε 7-D, s = out-of-fold residual sd), padding N(0, I). FRS's LIBERO DSBC form.
- `map_lam_rec` → `dsbc_map` and `rbc_map` (`runs/mapper_vs_frs/frs_vs_residual/learners_map`): `dsbc_map` learns φ → the solved push p (3-D;
  0 on deferred chunks) and executes the chunk's fresh noise + μ(φ), i.e. the mapper's form. `rbc_map` learns the
  executed residual on dims 0–5 from the same rollouts (the matched action residual).
- Same held-out seeds 120–129, normal and 6 cm perturbed starts, `base` shared with the earlier learner arms.

Decision rules (written before any run):
- Stage 1: *mapper is faithful* if the median executed ratio of `map` (shrink_exec) is within 0.9–1.1. *Mapper ≈ direct*
  if |`map` − `direct`| ≤ 5 points (main tier). *Our FRS variant was representative* if |`frs_paper` − `frs`| ≤ 5; *it
  favoured FRS* if `frs_paper` ≤ `frs` − 10.
- Stage 2: *the mapper can take FRS's place as the DSBC labeller* if `dsbc_map` ≥ `dsbc_paper` − 5 on held-out seeds with
  a normal start; *it is better* if `dsbc_map` ≥ `dsbc_paper` + 10 and the gap is not smaller on perturbed starts.
  *Noise space matters with mapper labels* if `dsbc_map` ≥ `rbc_map` + 10; *it does not* if they are within 5 on both
  starts.
Smoke finding that set the stage-2 source (2026-12-17, task 12, 2 episodes, before any full run): the full-offset
mapper is faithful (executed ratio median 0.97; direct 1.00) but pi0.5 has little gain from noise, so it needs pushes of
3–6 per element (some at the ±6 clip, raised to ±8) and |z|²/n of 2–10, against 2–5 for `frs_paper` (calibration
FRS 3.49). Labels that far from N(0, I) would make `dsbc_map` a residual forced through extreme noise rather than FRS's
role. So stage 2 uses the same-strength mapper (`map_lam_rec`) as the source of `dsbc_map` / `rbc_map`; the
full-offset `map` stays in stage 1 only. The λ-mapper rule: *faithful* if its executed ratio / λ is within 0.9–1.1.
Caveats: `frs_paper` keeps our commander's speed (FRS normalizes the direction and halves it for "small" motions);
it changes three things at once versus `frs` (reference rotation / gripper, padding 0, chunk averaging). The mapper
pushes translation only, and its initial gain is a guess that the secant corrects.

## Stage 1: zero-shot steering (oracle commands)
| arm | per chunk while the oracle commands (otherwise: policy alone) |
|---|---|
| `base` | policy alone throughout (no commander) |
| `direct` | execute r (the reference itself; FRS's "directly execute" baseline) |
| `frs` | z = reverse-Euler-invert(r, 10 steps); execute decode(z) |
| `blend` | a0 + λ·(r − a0) on dims 0–2 (**shrunk residual**); λ = median FRS shrink factor from the calibration step |
| `hybrid` | `blend` while the hand is > 8 cm from the current target, `frs` within 8 cm (noise only near decisions) |

- Calibration (open loop, before the full run): on the policy's own states (seeds 90–99 = LIBERO init states 40–49
  of every chosen task), compute r, FRS(r) and a0. Shrink factor per chunk = ((FRS(r) − a0)·d) / ((r − a0)·d) over the executed rows,
  translation only, where d is the commanded direction. λ = median. Also record: the policy's own chunk inverted and
  re-decoded (reconstruction error), |z|²/n of FRS noise vs N(0, I) (1 ± 0.04), how much FRS moves the dims we did not
  edit (rotation, gripper), and determinism (same noise → same action).
- Seeds 100–109 per task, paired across arms (same init state, same noise stream per chunk index).
- Metrics: success; steps; first hold; steered chunks; |z|²/n; knocks (object moved > 2 cm before the first hold);
  container moved. Per steered chunk: progress along d (cm, from the hand trajectory) and **affordance deviation** (the
  executed motion's component orthogonal to d, mainly z, which tells whether FRS "goes down to grasp" when told to
  move sideways).

**Decision rule (stage 1), pooled over tasks, paired by (task, seed):**
1. *FRS reproduced* if `frs` ≥ `base` + 10 points and > `direct`. If not, stop and debug (reference construction,
   speeds, deferral) before reading 2–3.
2. *FRS ≈ shrunk residual* if |`frs` − `blend`| ≤ 5 points and the per-task differences have no consistent sign
   (sign test p > 0.2).
3. *Noise-specific remainder* if `frs` ≥ `blend` + 10. It *sits at decision points* if additionally `hybrid` is within
   5 of `frs`.

## Stage 2: distillation (DSBC vs residual BC)
- Data: a fresh FRS collection with features recorded (seeds 100–119; 100–109 replay stage 1), successful episodes only;
  tasks with < 3 successes are not trained. Per chunk: features φ(o), the executed noise z (FRS's
  inverted noise on steered chunks, the sampled noise on deferred ones), the executed action, and a0.
- Features φ (identical for every learner): mean-pooled final-layer prefix tokens of pi0.5 (images + prompt + state)
  plus the 8-dim robot state. This approximates a learner on the VLA's own representation.
- Learners, one per task, ridge regression with the same features and regularisation chosen by 5-fold CV:
  - `dsbc`: φ → z (dims 0–6, all H rows); execute decode(μ(φ) + s·ε). s = the per-dim residual std, so |z|²/n
    stays ≈ 1, and padding dims are N(0, I) (FRS App. C).
  - `rbc`: φ → Δ = executed − a0 on dims 0–5 (gripper left to the policy); execute a0 + μ(φ).
  - `rbc_tr`: `rbc` on dims 0–2 only (closest to `blend`).
- Evaluation without a commander, on held-out init states (seeds 120–129 = init states 20–29) and on **perturbed starts**
  (same seeds, after a scripted 6 cm horizontal + 2 cm up random hand displacement before the policy starts), with `base`
  alongside.
- **Decision rule (stage 2):** *DSBC reproduced* if `dsbc` ≥ `base` + 10 on held-out seeds. *Noise space matters for
  distillation* if `dsbc` ≥ `rbc` + 10, and the gap is ≥ that on held-out seeds on perturbed starts. *It does not* if
  `rbc` or `rbc_tr` is within 5 of `dsbc` on both.

## Sanity checks (in every summary)
Determinism (same noise twice → max action difference 0); our denoiser vs openpi's sampler (check_sampler);
reconstruction of the policy's own chunk under 10-step reverse Euler; λ with its spread; `direct` must move the hand
along d (progress > 0 on ≥ 90 % of steered chunks); the oracle's targets must be reachable (scripted full controller
with the gripper on 2 seeds per task, ≥ 80 % success).

## Known caveats
- The oracle replaces the VLM, so this measures how a command enters the policy, not VLM quality.
- FRS's paper details (chunk averaging of the noise, the exact reference speed) are approximations. App. C was read only
  as a summary.
- One reference construction (a0 with replaced translation). FRS's "servo straight" reference may zero the rotation.
- Ridge learners stand in for FRS's DSBC network, and both arms get the same capacity. A deterministic noise mean would
  sit near the origin, which FRS calls OOD; the noise policy therefore adds the per-dim out-of-fold residual spread.
- Stage 2 trains on FRS rollouts only, so the residual learners imitate FRS's executed offsets (not their own rollouts).
- 10 seeds per task. A 10-point difference over about 120 paired episodes is roughly 2 SE.
