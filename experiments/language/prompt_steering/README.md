# Steering with words, and inverting a planner's correction

**In short.** Changing the prompt moves the hand by a few millimetres and swapping the object noun hardly changes where pi0 goes. A correction can be reproduced through noise, but only with noise far from ordinary.

## Run

```bash
bash experiments/language/prompt_steering/run.sh
```

The live planner needs a VLM login ([docs/INSTALL.md](../../../docs/INSTALL.md)); model names are arguments. Part A was only run as a pilot (3 + 3 states).

## Question

`vlm_planner` needs a planner and pushes the noise away from the prior. Can steering come from the prompt
instead? Is a planner-corrected chunk ever "in distribution" for pi0?

## Design

- **A. Prompt as primitive**: modifier words ("grasp forward", "move left and pick up the ketchup"); their
  effect on pi0's actions with the same noise, and the same effect as a noise offset
  `dz = inv_base(B) − inv_base(A)` (FlowDAgger). **Only a pilot exists** (3 train + 3 test states); the full
  run was stopped after 2 training episodes so that D could run first.
- **B. Astra demonstrates, pi0's flow is inverted** (task 58, 6 episodes): per 8-step chunk, Astra's corrected
  chunk `a* = base + level·direction` is inverted to z* and compared with pi0's own noise. Arm `direct` executes a*
  (seeds 100–102); arm `inv` executes `decode(z* + 0.3ε)` (seeds 100–102).
- **C** (offline, 191 chunks from B): which change gets Astra's correction out of pi0 at the same observation,
  and how typical is the noise it needs? Prompt changes (sub-task, seen phrasing, direction words, classifier-free
  guidance), flow-level guidance and SDEdit, noise edits, and selection among pi0's own samples.
- **D. Noun swap** (tasks 58 and 46, pi0 and pi0.5): same scene, same noises, only the object noun changes, in the
  task's own phrasing and in the LIBERO-Object phrasing. Open loop: 10 init states × 16 noises; closed loop:
  3 seeds, which object is lifted > 5 cm within 200 steps.
- **E** (offline): can z* from chunk i be reused at a later chunk j instead of asking Astra again?

## Results

**A** (pilot): the words barely move the hand (median 0.26–0.31 cm over 8 steps for "move <dir> and pick up the X",
0.88 cm for "grasp forward"; cross-state consistency cos 0.26–0.48, and e.g. "left" and "right" both drift toward
−y). The inverted word effect is huge (‖dz‖ ≈ 35 with ‖z‖ ≈ 40), only 2% of it lies in the executed block, and
its split-half cosine is ≈ 0: no reusable language template.

**B** (6/6 episodes successful; 191 chunks with median correction 3.6–4.9 cm):
- Inversion reproduces a* to 0.006–0.007 cm, gripper 100%.
- z* is atypical: \|z\|²/n 1.49–1.67 (N(0, I): 1.00 ± 0.035; chi z-score +14 to +19); executed block 2.9–4.3,
  vs ~1.0 for sampled noise and 0.6 for the inversion of pi0's own chunk.
- The corrected action lies far outside pi0's sample cloud: Mahalanobis 13–16 (pi0's own chunk 1.6–1.8); 0% of
  chunks within 3.
- The correction is robust around z*: decoding `z* + σε` keeps it fully up to σ = 1 (retention 1.00–1.07; the
  same σ around pi0's noise: 0). Rescaling z* to the typical norm keeps only 0.65–0.71.

**C** (retention: 1 = Astra's full correction, 0 = pi0 alone; typicality: executed-block \|z\|²/n after inverting
under the task prompt, pi0's own chunks ≈ 0.62):

| Method | Retention | Error (cm) | Typicality |
|---|---:|---:|---:|
| base (pi0 alone) | 0.00 | 3.83 | 0.62 |
| direct a* | 1.00 | 0.00 | 3.37 |
| prompt: sub-task / seen phrasing / direction words | −0.01 / 0.01 / 0.00 | 3.78–3.98 | 0.66–0.74 |
| prompt: classifier-free guidance w = 3 | −0.01 | 4.39 | 0.98 |
| flow: guided λ 0.3 to the end | 0.75 | 1.12 | 2.53 |
| flow: SDEdit t0 = 0.3 | 0.42 | 2.39 | 1.47 |
| noise: z0 + (z* − zc) | 1.01 | 0.19 | 3.65 |
| noise: z* rescaled to the typical norm | 0.66 | 1.31 | 2.02 |
| noise: `direction_templates` template push | 1.20 | 1.71 | 4.53 |
| select: best of 256 pi0 samples | 0.20 | 3.14 | 0.69 |
| select: near z*, closest to base, r ≥ 0.8 | 0.84 | 0.72 | 2.88 |

Inverting a* under the other prompts does not make it typical either (executed block 3.2–4.1).

<img src="../../../results/language/prompt_steering/C_compare/fig_12c_tradeoff.png" width="90%" alt="prompt_steering C retention vs typicality">

*Left: retention vs typicality per method (median over 191 chunks); grey band = pi0's own outputs (≤ 95th pct).
Every method that keeps most of the correction needs atypical noise; everything typical keeps ≤ 0.2. Right: the
typicality needed grows with the size of Astra's correction.*

D noun swap ("follows" = the prompted object is the most frequent target; closed loop = correct object lifted):

| Task (target) | Model | Open loop: nouns followed | Closed loop: correct lifts |
|---|---|---:|---|
| 58 (ketchup), 5 objects | pi0 | 2/5 | 2/30: cream cheese 2/6, ketchup 0/6, others 0/6 |
| 58 | pi0.5 | 1/5 | 14/30: alphabet soup 6/6, cream cheese 6/6, tomato sauce 2/6, **ketchup 0/6**, butter 0/6 |
| 46 (alphabet soup), 4 objects | pi0 | 1/4 | 0/24, the true target included |
| 46 | pi0.5 | 2/4 | 6/24: alphabet soup 6/6, others 0/6 |

The task's own phrasing and the LIBERO-Object phrasing give the same results. pi0.5's open-loop endpoint covers
only its 10-step chunk, so the closed-loop column is the comparable one.

E (191 chunks; retention of Astra's correction at the later chunk):
- One chunk later: 0.50 overall; **0.93–0.97 when Astra's direction is unchanged**, −0.1 to −0.2 when it changed.
  Two chunks later, same plan: 0.78–0.83. Reusing the action residual instead is exact while the plan holds (1.00).
- The noise offset of the same correction drifts: cosine 0.73 (lag 1) → 0.57 (lag 4) under the same plan, 0.0
  when the plan changed. The spread of jittered decodes only weakly flags failures (Spearman 0.28–0.45).

## Conclusion

- **Language is not a steering channel for pi0-LIBERO**: sub-tasks, rephrasing, direction words and guidance
  leave the actions unchanged, and pi0 mostly ignores even the object noun. pi0.5 follows the noun for some
  objects (alphabet soup, cream cheese), but not for the true target of task 58.
- **No free lunch in the noise**: every way of making pi0 execute the correction uses noise 2–4× the prior's
  energy in the executed block; selection among typical samples keeps ≤ 0.2 of it. The correction is stable
  around z*, but z* is not where pi0 samples.
- Inverted noise is per state and per plan; while the plan holds, reusing the action residual is simpler.

Files: [A, pilot](../../../results/language/prompt_steering/A_prompt_words_pilot/summary.md), B [direct](../../../results/language/prompt_steering/B_direct/summary.md),
[direct seeds 101–102](../../../results/language/prompt_steering/B_direct3/summary.md), [inv](../../../results/language/prompt_steering/B_inv/summary.md),
[C](../../../results/language/prompt_steering/C_compare/summary.md), D [pi0](../../../results/language/prompt_steering/D_noun/summary.md), [pi0.5](../../../results/language/prompt_steering/D_noun_pi05b/summary.md),
[pi0 aim](../../../results/language/prompt_steering/D_noun_pi0_aim/summary.md), [E](../../../results/language/prompt_steering/E_reuse/summary.md). GIFs and chunk data are local in `runs/language/prompt_steering/`.
