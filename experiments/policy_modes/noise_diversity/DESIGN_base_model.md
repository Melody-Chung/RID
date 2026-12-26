# `noise_diversity` (base model): does fine-tuning narrow pi0.5's noise? pi0.5 base vs pi0.5-DROID on the same DROID frames

## Question
On pi0.5-LIBERO the observation nearly fixes the action: 64 noises at one state spread by ~0.36 cm (`jacobian`, pi0) while
steering needs ~4 cm per chunk, so noise is a linearly rescaled action space (`frs_vs_residual` discussion). Is that narrowness
made by fine-tuning on a small dataset, or is it already in the pre-trained base model? This experiment compares
`pi05_base` (not fine-tuned) with `pi05_droid` (fine-tuned from it on DROID) on the frames and noises of `noise_diversity`.
The LIBERO side (base on LIBERO frames, out of distribution) is a later step of the 2 x 2 design and is not run here.

## Why DROID first
- `pi05_base` was pre-trained with DROID in its mixture. Its `droid` normalization statistics match `pi05_droid`'s
  within 3 % on every action and state dim (checked 2026-12-17), so both output the same thing: 7 joint velocities +
  gripper at 15 Hz. On DROID frames the base model is in distribution, so a wider spread can be read as real
  behavioural options rather than confusion.
- On LIBERO the base model has never seen the end-effector-delta action format, the simulated images or the scenes.

## Control vs treatment
- Control: `pi05_droid` (`noise_diversity` data, `runs/policy_modes/noise_diversity/finetuned/pi05_droid.npz`, already collected).
- Treatment: `pi05_base` loaded with the `pi05_droid` train config (same transforms, horizon 15, `droid` statistics
  from the base checkpoint's own assets).
- Paired: same 184 states (`runs/policy_modes/noise_diversity/finetuned/frames.npz`), same K = 64 noises (`default_rng(0)` stream, identical draws),
  same Jacobian states (60).

## Steps
| step | what | done when |
|---|---|---|
| S0 | download `pi05_base`, md5-verify | done 2026-12-17, `.local/models/pi05-base` |
| S1 | ``noise_diversity` collect.py` gets `--name` (output file name; default = config); smoke 2 states into `runs/policy_modes/noise_diversity/base/smoke` | runs; determinism 0; noises identical to `noise_diversity`'s |
| S2 | full collect: 184 states x 64 noises + Jacobians on 60 states -> `runs/policy_modes/noise_diversity/base/pi05_base.npz` | file + sanity json |
| S3 | `analyze.py`: `noise_diversity` metrics for both models, plus paired per-state comparisons | `runs/policy_modes/noise_diversity/base/report/summary.md` + figure |
| S4 | export to `results/policy_modes/noise_diversity/base/`, section in the README | |

## Metrics (all from `noise_diversity`, first 8 executed steps, hand displacement in cm via Panda FK)
- Spread: PC1 sd of the K = 32 displacements (cm); relative spread = PC1 sd / |mean motion|.
- Gripper split (minority share >= 20 %), real choice (`primitives` definition), scale-free bimodality, noise -> mode accuracy.
- Jacobian: same-dim share, within +-2 steps, gain, non-linearity, effective rank.
- New, paired: per-state ratio of spreads (base / droid), sign test over states; McNemar-style counts for real choice.
- Agreement with the data: cos(first action, logged joint velocity) and cos(mean 8-step displacement, logged); the
  same spread metrics restricted to states where the model's mean motion agrees with the log (cos > 0.7), so that a
  wide spread from a model that does not know what to do is not counted as diversity.

## Decision rule (fixed before the run)
- Fine-tuning narrows the noise: base median spread >= 1.5 x droid's (paired, sign test p < 0.01) AND base real-choice
  share >= droid's + 10 points, with base agreement with the log not far below droid's (cos median >= 0.8).
  -> the base model (or a lightly fine-tuned one) is where noise steering has room; next: LIBERO side of the 2 x 2 and
  a fine-tune that keeps diversity.
- Not narrowed: base spread within 1.25 x of droid's and real-choice share within 10 points.
  -> narrowness is a property of the pre-trained policy too; noise steering on pi0.5 is a rescaled residual everywhere.
- Wider but unreliable: base spread >= 1.5 x but agreement with the log clearly lower (cos median < 0.8) -> the extra
  spread is mostly uncertainty about the task, report the agreeing-state subset as the deciding number.

## Known caveats
- droid_100 frames are in both models' training data (seen data); the base saw DROID mixed with much else.
- Open loop on logged frames: what the policy would do, not whether it succeeds.
- Horizon 15 for the base model follows the DROID config; the base was pre-trained with its own horizon. The first 8
  steps are what is measured.
- The base model is meant for fine-tuning; prompts are the DROID task strings, without any subtask prediction step.
