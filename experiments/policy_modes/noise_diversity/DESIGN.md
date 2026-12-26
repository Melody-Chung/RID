# `noise_diversity` roadmap: is noise steering more useful on pi0-DROID / pi0.5-DROID than on pi0-LIBERO?


## Question
Noise can only select among behaviours the policy already assigns probability to at that state. On pi0-LIBERO the
per-state action distribution is narrow (`primitives`: few real choices, PC1 ~0.5 cm; `jacobian`: noise->action Jacobian ~diagonal),
so noise steering degenerates into an action residual. DROID was collected by ~50 people in hundreds of scenes, so its
per-state distribution should be wider. Is it, for pi0-DROID and pi0.5-DROID, measured the same way?

Offline only: real DROID observations (droid_100), no simulator, no robot.

## Steps
| step | what | output | done when |
|---|---|---|---|
| S0 | Download `pi0_droid`, `pi05_droid` checkpoints (gs://openpi-assets) and RLDS `droid_100` (gs://gresearch, has joint positions; the HF LeRobot copy only has the Cartesian pose) | `.local/cache/openpi/...`, `.local/data/droid_100_rlds/` | files present |
| S1 | `droid_data.py`: TFRecord reader without TensorFlow; pick 2 frames per episode (200 states), resize images with pad to 224; fit joint-velocity -> joint-delta scale and check Panda FK against the logged Cartesian pose | `runs/policy_modes/noise_diversity/finetuned/frames.npz`, `calib.json` | FK error < 1 cm |
| S2 | `collect.py`: per model, per state, K=64 shared noises decoded in batch; sanity: determinism, correlation of pi0's first action with the logged joint velocity; Jacobian (noise rows 0-9 x dims 0-7 -> action rows 0-9 x dims 0-7, h=0.5 and 2.0) on 60 states | `runs/policy_modes/noise_diversity/finetuned/<model>.npz` | both models |
| S3 | `analyze.py`: the same metrics for pi0-DROID, pi0.5-DROID and pi0-LIBERO (`jacobian` data, re-scored with the same code, K=32 for all) | `runs/policy_modes/noise_diversity/finetuned/report/summary.md`, figures | tables + figures |
| S4 | Report | | |

## Metrics (8 executed steps, hand displacement in cm via FK / the LIBERO mapper)
- spread: PC1 sd of the K displacements (cm), and relative spread = PC1 sd / |mean motion| (scale-free)
- gripper split: minority share of the gripper sign
- real choice (`primitives` definition): 2-means on displacement (+ gripper); minority >= 20 % and centres >= 2 cm apart or a
  different gripper sign. Also a scale-free version: centre gap >= 2 pooled within-cluster sd.
- noise separability at real-choice states: cross-validated linear classifier from the noise (rows 0-9) to the cluster;
  accuracy vs majority (can noise *select* a mode, and is the mode readable from a few noise dims?)
- Jacobian: dim_diag, near2 (within +-2 rows), far5, gain, nonlin, effective rank (`jacobian` definitions, rows 0-9)

## Decision rule
- real-choice share clearly higher than pi0-LIBERO (e.g. > 20 % vs ~4 %) and modes separable in noise -> DROID + Isaac sim
  (sim-evals / IsaacLab-Arena) is worth it.
- similar to LIBERO -> off-the-shelf VLAs are not enough; train steerability in (`grasp_words`-style diverse data + OT / immiscible
  coupling).

## Caveats known in advance
- DROID actions are joint velocities at 15 Hz; LIBERO actions are end-effector deltas at 20 Hz. 8 steps = 0.53 s vs 0.4 s,
  hence the scale-free metrics.
- Open loop on logged frames: says what the policy *would* do, not whether it succeeds.
- droid_100 is 100 episodes of the training distribution (seen data), LIBERO states are from unseen libero_90 tasks.
