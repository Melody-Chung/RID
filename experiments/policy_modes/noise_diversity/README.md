# How diverse is the noise, and does fine-tuning narrow it?

**In short.** pi0.5-DROID is the most diverse of the fine-tuned models (a real choice at 28 % of the states, pi0-LIBERO 11 %), and the pi0.5 **base** model is far wider than its fine-tuned version: hand spread 2.74 cm against 0.73 cm on the same frames. Noise outside the usual range gives jerky motion, not new behaviour.

## Run

```bash
bash experiments/policy_modes/noise_diversity/run_finetuned.sh      # pi0-DROID, pi0.5-DROID, against pi0-LIBERO
bash experiments/policy_modes/noise_diversity/run_base.sh           # pi0.5 base on the same frames and noises
```

Needs the `droid_100` data ([docs/DATA.md](../../../docs/DATA.md)) and the states of [noise_action_map/jacobian](../../noise_action_map/jacobian).

> **Correction.** The sentence “the noise does not tell which mode you get” below rests on 32 samples per state. With 512 samples a linear probe reads the mode from the
> noise with AUC 0.89–0.97 ([mode_commitment](../mode_commitment)); with 32 samples the same probe gets 0.61–0.69.

## Fine-tuned models

### Question

Noise can only select among behaviours the policy already gives probability to at that state. `primitives`
and `jacobian` found pi0-LIBERO's per-state distribution narrow (noise ≈ an action residual). DROID was collected by ~50
people in hundreds of scenes, so pi0-DROID and pi0.5-DROID might hold several ways of doing the same thing. Do they,
and can the noise pick among them? (`grasp_words` is the separate top-vs-side grasp study.)

### Design

(open loop, no simulator; [DESIGN](DESIGN.md))
- **Control**: pi0-LIBERO on the 517 `jacobian` states (unseen libero_90 tasks 58, 46, 33).
- **Treatment**: pi0-DROID (chunk 10) and pi0.5-DROID (chunk 15) on 184 real frames of `droid_100` (46 episodes
  that have an instruction, 4 frames each): exterior + wrist image, joint positions, gripper, prompt.
- Per state, the same 32 noises are decoded; the first 8 steps are turned into hand displacement (cm). DROID outputs
  joint velocities: integrated with a per-joint scale fitted on the dataset (R² 0.72–0.84) and Panda forward
  kinematics (error vs the logged pose 0.00001 cm). LIBERO uses the `vlm_planner` mapper.
- Metrics: spread across noises (sd along the main axis, and relative to the motion); **real choice** (`primitives`
  definition: the samples split into two groups, the smaller ≥ 20 %, ≥ 2 cm apart or a different gripper command);
  **can the noise tell the mode** (4-fold nearest-centroid classifier from the noise to the group, vs always guessing
  the larger group); noise → action Jacobian on 60 states (`jacobian` definitions, rows 0–9).
- Sanity: decoding is deterministic (max difference 0); the mean first action points along the logged joint velocity
  (cos +0.98 pi0-DROID, +0.96 pi0.5-DROID), so the inputs are wired correctly.

### Results

| Metric (median over states) | pi0-LIBERO | pi0-DROID | pi0.5-DROID |
|---|---:|---:|---:|
| States | 517 | 184 | 184 |
| Mean hand motion over 8 steps (cm) | 4.64 | 3.19 | 2.93 |
| Spread across noises (cm); 90th percentile | 0.55; 1.05 | 0.52; 1.27 | **0.73; 1.88** |
| Spread / motion | 0.13 | 0.15 | **0.23** |
| States with a real choice | 11 % | 15 % | **28 %** |
| … of which two motion modes (not gripper) | 5 % | 11 % | **19 %** |
| Bimodal beyond a Gaussian cloud's 99th percentile, or gripper split (scale-free) | 8 % | 10 % | 16 % |
| Noise → mode classifier vs majority guess (choice states) | 69 % vs 66 % (n=55) | 66 % vs 66 % (n=28) | 66 % vs 62 % (n=51) |
| Jacobian: response on the same dim / within ±2 steps | 0.86 / 0.89 | 0.69 / 0.84 | 0.61 / 0.73 |
| Jacobian effective rank | 14.8 | 15.3 | 10.1 |

<p><img src="../../../results/policy_modes/noise_diversity/finetuned/fig_diversity.png" width="100%" alt="noise_diversity noise diversity, three models"></p>

How to read the figure: (a, b) cumulative share of states up to a given spread; a curve further right means the
noise moves the hand more. (c) share of states with a real choice. (d) bars = how often the noise predicts which
group a sample falls in, dashed = always guessing the larger group; a bar at the dashed line means the noise does not
tell the mode. (e) where a unit noise change lands; high "same dim" and "within ±2 steps" = like an action residual.
(f) the 32 samples of one typical state.

### Conclusion

- **pi0.5-DROID's noise is the most diverse**: about 1.5× pi0-LIBERO's spread (2× relative to the motion) and
  2.5× as many states with a real choice, most of them two motion modes. pi0-DROID is only slightly above
  pi0-LIBERO. This is the opposite of the guess that pi0-DROID, which follows language less, would leave more to
  the noise.
- **But the noise does not tell which mode you get**: at choice states a classifier from the noise does no better
  than always guessing the larger group (66 % vs 62–66 %). The mode depends on the noise in a way that is not
  readable from it, so "pick a mode by picking a noise" is not available off the shelf; only sampling several
  noises and choosing one (best-of-N) is.
- The DROID Jacobians are less diagonal, but their action dims are joint velocities, where moving one joint
  already moves the hand along several axes, so this is not directly comparable with LIBERO's end-effector dims.
- Decision: the gain from DROID is real but modest (spread < 1 cm at the median). Moving to DROID + Isaac
  simulation is only worth it together with a way to *find* the modes in the noise (e.g. a learned noise actor,
  OT / immiscible coupling during fine-tuning); otherwise train the steerability in on our own diverse data.

#### Ordinary against out-of-distribution noise

**Why the norm, not "beyond 2 sd"**: for ordinary noise z ~ N(0, I), 4.6 % of the entries are beyond 2 sd in every
sample (about 15 of pi0-DROID's 320 numbers), so a per-element rule would call every sample OOD. The right statistic
is the norm: |z|²/n = 1 ± √(2/n) (± 0.08 for n = 320, ± 0.035 for LIBERO's 1600). `prompt_steering` B's inverted corrections had
|z|²/n = 1.5–1.7, clearly OOD by this rule.

### Design

40 states per model, same observation. Control: 32 ordinary noises (16 as the reference cloud, 16 as the
in-distribution test). OOD: **inflated** s·z (s = 1.5 / 2 / 3, |z|²/n = 2.25 / 4 / 9) and **shifted** z + a fixed offset
with the same norm (s = 1.5 / 2), 16 samples each. Measured on the 8 executed steps: spread, distance from the
reference cloud (median Mahalanobis; ordinary samples give 1.5), mean drift, jerkiness (mean second difference of the
actions, relative to ordinary noise) and actions beyond the limit.

### Results

(medians; full tables in [summary_ood.md](../../../results/policy_modes/noise_diversity/finetuned/summary_ood.md))

| Model | Condition | \|z\|²/n | Spread × | Mahalanobis | Drift cm | Jerkiness × | Beyond limit |
|---|---|---:|---:|---:|---:|---:|---:|
| pi0-LIBERO | ordinary / inflate 1.5 / 2 / 3 | 1 / 2.25 / 4 / 9 | 1 / 1.5 / 2.2 / 3.7 | 1.5 / 2.6 / 3.7 / 8.6 | 0.2 / 0.4 / 0.7 / 1.2 | 1 / 2.7 / 8 / 41 | 0 / 0 / 0 / 0.8 % |
| pi0-DROID | same | same | 1 / 1.6 / 3.2 / 6.6 | 1.6 / 2.8 / 5.1 / 14 | 0.2 / 0.3 / 0.6 / 1.9 | 1 / 2.9 / 18 / 71 | 0 / 0 / 0.1 / 2.5 % |
| pi0.5-DROID | same | same | 1 / 2.1 / 4.6 / 8.2 | 1.5 / 4.8 / 12 / 27 | 0.2 / 0.6 / 1.3 / 2.9 | 1 / **11** / 38 / 124 | 0 / 0 / 0.9 / 16 % |
| all three | shift 1.5 / 2 | 2.25 / 4 | 1.1–1.4 / 1.2–2.3 | 2.6–4.6 / 3.8–11 | 0.7–1.4 / 1.3–3.3 | 2.6–10 / 8–34 | ≈ 0 |

<p><img src="../../../results/policy_modes/noise_diversity/finetuned/fig_ood.png" width="100%" alt="noise_diversity ordinary vs OOD noise"></p>

### Conclusion

- Random OOD noise does not unlock new, clean behaviours: it gives a wider spread of the **same** motion, a small
  drift, and mainly **jerky** actions; already at 1.5× the norm the jerkiness is 2.7–11× that of ordinary noise and
  the samples leave pi0's own action cloud.
- The DROID models react more strongly than pi0-LIBERO, pi0.5-DROID most (jerkiness 11× at 1.5×, 16 % of actions
  beyond the limit at 3×): the model with the most in-distribution diversity is also the most fragile outside it.
- A shifted offset of the same norm moves the mean by 1–3 cm with little extra spread, i.e. an action-residual-like
  push, again with jerkiness.
- Contrast with `prompt_steering` B: inverted corrections are also OOD (|z|²/n 1.5–1.7) yet decode to the smooth demonstrated
  chunk, because they are a specific noise, not a random one. OOD noise is useful only when it is constructed from a
  target (which is copying the answer); random OOD noise is degraded behaviour. Steering should stay near |z|²/n ≈ 1.

### Caveats

Open loop on logged frames (what the policy would do, not whether it succeeds); DROID frames come from
its training data, which, if anything, makes a model more decisive, while the LIBERO states are unseen tasks; 8 steps
are 0.53 s on DROID (15 Hz) and 0.4 s on LIBERO (20 Hz), hence the relative spread; 184 vs 517 states.

Files: [summary.md](../../../results/policy_modes/noise_diversity/finetuned/summary.md), [summary_ood.md](../../../results/policy_modes/noise_diversity/finetuned/summary_ood.md), [summary.json](../../../results/policy_modes/noise_diversity/finetuned/summary.json), [calib.json](../../../results/policy_modes/noise_diversity/finetuned/calib.json).
Code: `experiments/policy_modes/noise_diversity/` (`rid/droid_data.py`, `collect.py`, `analyze.py`, `ood.py`).

## Base model against fine-tuned model

**Question.** Is the narrow noise of the fine-tuned models a result of the fine-tuning?

**Design.** pi0.5 base and pi0.5-DROID on the same 184 DROID frames with the same 32 noises per state; first 8 steps, hand displacement in cm. The decision rule was written before the run ([DESIGN_base_model.md](DESIGN_base_model.md)).

| Metric (median over states) | pi0.5-DROID (fine-tuned) | pi0.5 base |
|---|---:|---:|
| Mean hand motion (cm) | 2.93 | 2.42 |
| Spread across noises (cm) | 0.73 | **2.74** |
| Spread / motion | 0.23 | 0.96 |
| States with a real choice | 28 % | **89 %** |
| Bimodal beyond a Gaussian cloud, or gripper split (scale-free) | 16 % | 12 % |
| Direction of the mean motion against the log (cosine) | 0.92 | 0.82 |

- The base model is wider at 181 of 184 states (median ratio 3.6, sign test p = 8.5 × 10⁻⁵⁰). By the preset rule, **fine-tuning narrows the noise**.
- Most of the difference is width, not separate modes: the scale-free test finds two groups about as often in both models.

<p><img src="../../../results/policy_modes/noise_diversity/base/fig_base_vs_finetuned.png" width="100%" alt="base against fine-tuned pi0.5"></p>

**Caveats.** Open loop on logged frames. The LIBERO half (pi0.5 base against pi0.5-LIBERO) was planned and not run.

Files: [summary.md](../../../results/policy_modes/noise_diversity/base/summary.md)
