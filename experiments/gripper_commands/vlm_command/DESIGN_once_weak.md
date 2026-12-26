# `vlm_command`-once-weak: the same single call, from a weak VLM

Written 2026-12-23, before any call of this part on a real image (one format check on blank images was made). Request: "connect a dumb GPT model
and look at the result". Follow-up of [DESIGN_once.md](DESIGN_once.md); its code, starts, prompts and tests are reused, only the model changes.

**Question**: when the VLM that gives the gripper command is weak, does sending the command through the noise beat sending it as a residual?

**Why.** With Astra (gpt-6.3-astra, medium) the two channels did not differ (far starts: 0.67 vs 0.58 and 0.67 vs 0.62), because Astra delayed the residual `close`
to about step 20, when the hand was down. A scripted `close` at step 0, i.e. a commander with no sense of timing, gave noise 0.67 vs residual 0.17. A weak model
should lie between the two.

**Control vs treatment**
- Model: `gpt-5.6-luna`, effort `low` (the oldest small model that the Codex account offers). Fixed before the run; no other weak model is tried and dropped.
- Arms with calls: `once_pos_noise`, `once_pos_resid`, `once_img_noise`, `once_img_resid`. Same prompt text as for Astra.
- Same 72 starts as `vlm_command`-once (seeds 110–121, tasks 46 / 58, heights 5 / 10 / 15 cm), same noise streams. `pi0`, `noise_now` and `resid_now` do not depend on the
  model and are taken from that run. The smoke repeats `pi0` on seed 150 and must reproduce the old row (check that the two runs are comparable).

**Primary** (same as DESIGN_once.md): far starts (10 / 15 cm, n = 48), `once_pos_noise` − `once_pos_resid` and `once_img_noise` − `once_img_resid`, Holm-corrected.
**Decision rule**: "noise > residual" if the 95 % interval of the paired difference (bootstrap over task × seed) is above 0 and the Holm-corrected exact McNemar p < 0.05;
mirror case "residual > noise"; else "no difference shown".

**Secondary**: weak − Astra within each channel (same starts), and the difference of the two channel gaps; each arm vs `pi0`; the chosen command, `start_step`, and
the hand height when the command begins (does the weak model really time worse?).

**Reading the result**
- noise > residual, and the weak model starts the residual too early → the noise makes up for bad timing of a live VLM. Claim "useful" only if the noise also beats `pi0`.
- no difference and the weak model times as well as Astra → the model was not weak at this task; says nothing about bad commanders.
- many `none` answers → both channels are π0 alone; report the share.

**Cost**: 288 calls of the small model (about 19k tokens each, mostly the fixed Codex prompt), 288 episodes, about 1 h.

**Caveats**: one weak model, one prompt; the starts are not new (the hypothesis comes from the same starts with other arms); one call per grasp; two objects.

## Result (2026-12-23, 72 starts per arm, 288 calls, none failed; written after the run, rule unchanged)

- **Primary** (far starts, n = 48): positions noise 0.67 vs residual 0.48, +0.19 [+0.04, +0.33], 11 / 2, Holm p = 0.045 → **noise > residual**. Images only 0.67 vs 0.54, +0.12 [−0.04, +0.31],
  10 / 4, Holm p = 0.18 → **no difference shown**. pi0 alone 0.46; the noise beats it (p = 0.006), the residual does not.
- **Which reading applies**: not "bad timing". The weak model's residual `close` begins at step 24 (positions, far starts, median), hand 3.9 cm above the object, like Astra (24, 4.0 cm). It is the `none` case: 29 of 72
  answers with positions, 19 of 72 with images only; Astra 0. Post hoc split (`decompose_weak.py`): at the far starts with `none` 0.67 vs 0.33 (8 / 0), at those with `close` 0.67 vs 0.62 (3 / 2).
- On the noise route the weak model always said `close` at step 0, so that arm equals the script `noise_now` at every start.
- **Claim allowed**: the noise command needs no timing decision, and a weak VLM often declines to make one. Not allowed: "the noise tolerates a live VLM's timing errors".
- **Open**: confirmation on new seeds; a residual prompt without `none`. → Both were run in [DESIGN_once_weak_confirm.md](DESIGN_once_weak_confirm.md): the difference holds but is half as large (+0.09, p = 0.049), and the `none`
  explanation above does not hold on the new starts.
