# `vlm_command`-confirm: does the weak-VLM result hold on new starts, and does it survive a residual that must choose a time?

Written 2026-12-23, before any run of this part. Follow-up of [DESIGN_once_weak.md](DESIGN_once_weak.md).

**What is being checked.** With `gpt-5.6-luna` (effort low), one call per grasp and positions given, the noise beat the residual from 10–15 cm (0.67 vs 0.48, n = 48, p = 0.045).
Two weak points: the starts had been used before, and 8 of the 9 net episodes came from starts where the weak model answered `none` (leave the gripper to pi0) on the residual route.

**Questions**
1. Does noise > residual hold on starts that no gripper experiment has used?
2. Is the gap gone when the residual route has no `none` option, so the weak model must choose a time?
3. Does the residual need a VLM at all? "Close at step 24", always, uses no VLM either, just as the noise arm turned out to equal "close at step 0".

**Design** (as DESIGN_once_weak.md unless stated)
- **Starts**: libero_90 tasks 46 (soup can) and 58 (ketchup), hand 10 and 15 cm above the object, seeds 122–145 → 2 × 2 × 24 = **96 starts per arm**.
  LIBERO has 50 initial states per task (`seed % 50`). `scripted_command` and `vlm_command` used states 0–21; these seeds are states 22–45, so the scenes are new as well, not only the noise.
- **Arms** (same start, same noise stream):

| Arm | Command | Calls |
|---|---|---:|
| `pi0` | none | 0 |
| `once_pos_noise` | weak model, one call, positions, through the noise; same prompt as before | 96 |
| `once_pos_resid` | the same, as a residual; same prompt as before | 96 |
| `once_pos_resid_must` | the same, as a residual, but the answer is `close` or `open` with a start step; `none` is not offered (prompt and schema). Nothing else changes | 96 |
| `resid_24` | no VLM: gripper action = close from step 24 on, at every start | 0 |

- Step 24 is not tuned here: it is the median start step at the far starts of the earlier run with positions, for the weak model and for Astra.

**Tests, in this order** (paired by start; interval = bootstrap over task × seed; p = exact McNemar)
1. **Primary**: `once_pos_noise` − `once_pos_resid`. "Confirmed" if the 95 % interval is above 0 and p < 0.05; otherwise "not confirmed" ("reversed" for the mirror case).
2. **Key secondary**: `once_pos_noise` − `once_pos_resid_must`. "Noise still wins" if the interval is above 0 and p < 0.05; "gap gone" if the interval's upper end is below +0.10; "residual wins" for the mirror
   case; otherwise "undecided". Counts as a test only if step 1 is confirmed; otherwise it is descriptive.
3. Descriptive, not corrected: `once_pos_noise` − `resid_24`; `once_pos_resid_must` − `once_pos_resid`; each arm − `pi0`; by object and height; the share of `none`; the start steps.

**Power**: if the earlier rates hold (only noise 23 %, only residual 4 %), n = 96 detects the primary difference with about 95 % probability; at half that difference, about 45 %. "Gap gone" needs a measured
difference near 0 or below, so "undecided" is a likely outcome of test 2 if a small gap remains.

**How the result may be used**
- 1 confirmed, 2 "noise still wins" → the noise helps a weak VLM even when the residual has to be timed.
- 1 confirmed, 2 "gap gone" → the advantage is only that the weak model may decline; a prompt fixes it. Not an advantage of the noise as such.
- 1 confirmed, `resid_24` ≥ noise → neither route needs a VLM here; the noise saves the choice of one constant.
- 1 not confirmed → the earlier p = 0.045 does not hold up; the README claim is withdrawn.

**Sanity**: the smoke (seed 150, 10 cm) must reproduce the `pi0` rows of the earlier smoke (first chunk and success); `once_pos_noise` with `close` at step 0 is the same computation as `noise_now`.

**Cost**: 480 episodes, 288 calls of the small model, about 1 h 40 min.

**Caveats**: one weak model; positions given; two objects; scripted start states; the simulator waits during the call.

## Result (2026-12-23, 96 starts per arm, 288 calls, none failed; written after the run, rule unchanged)

Success: pi0 0.48, noise 0.57, residual 0.48, residual that must choose a time 0.50, residual from step 24 without a VLM 0.52.

1. **Primary: confirmed**, narrowly. +0.09 [+0.02, +0.18], 13 / 4, p = 0.049; half the first estimate (+0.19). One episode the other way gives p = 0.08–0.10; per scene (both heights summed) 11 / 3, p = 0.057.
2. **Key secondary: undecided.** +0.07 [−0.01, +0.16], 11 / 4, p = 0.12.
3. **Descriptive**: noise − `resid_24` +0.05 [−0.03, +0.14], p = 0.33. Forcing a time adds 0.02 to the residual. `none` at 42 of 96 starts; the gap is the same with `none` (0.55 vs 0.45) and with `close` (0.59 vs 0.50).
   All of the difference is on the ketchup, mostly from 10 cm (11 vs 3 of 24). On the soup all arms, pi0 included, are identical at every start.

- **Use**: "confirmed" with "undecided" is none of the cases listed above. Allowed: with this weak model and positions, the noise is slightly better than the residual the model times itself. Not allowed: better than the residual
  as such, better because the model declines, or better than a residual with a fixed time.
- Post hoc (`check_confirm.py` → `check.md`): the noise lifts the object at some time more often (65 vs 52–53 of 96) but loses more of these grasps (10 vs 2–6), often because pi0 opens the gripper again.
