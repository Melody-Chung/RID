# Which rows of the noise matter, and is the gain tied to uncertainty?

**In short.** “The same push on every row” explains the templates (R² ≈ 0.89). The gain is not explained by how uncertain pi0 is.

## Run

```bash
bash experiments/noise_action_map/row_profile/run.sh
```

Needs the probe of [direction_templates](../direction_templates) (`run_elements.sh`).

## Question

How much noise does it take at chunk row h, dim d to change the action by one unit (gain g[h,d])?
Is that set by pi0's own uncertainty (the spread σ[h,d] over 64 samples)? Does it predict the templates
inverted in `direction_templates`?

## Design

No inversion, no branch execution. Per state:
- 64 noise samples give σ[h,d].
- ± pushes of each noise dim on all rows (eps = 0.25 / 1 / 3) give the gain g[h,d], linearity and cross-dim coupling.
- Pushes of a single row show how local the effect is in time.

| Run | Task | States |
|---|---|---|
| matched | libero_goal 0 (the same 50 states as the `direction_templates` probe, so H2 can be tested) | t = 0, 10, 20, 30 |
| phases | libero_goal 0 | 31, t = 0, 40, 80, 120 (before and after the grasp) |
| libero_goal_8 | put the bowl on the plate | 21 |
| libero_spatial_0 | pick up the black bowl … place it on the plate | 21 |
| libero_90_46 | pick up the alphabet soup and put it in the basket (unseen) | 32 |

## Results

- **H1, g ∝ σ? No**: across tasks corr(g, σ) is only 0.1–0.7 and the log-log slope 0.0–0.7 (proportional would be
  ~1).
- **H2, do they predict the templates?** (matched, translation / rotation dims)

  | Prediction | R² range |
  |---|---|
  | From the gain (0 parameters) | 0.41–0.94 |
  | From σ (1 parameter) | 0.66–0.91 |
  | **Same push on every row (1 parameter)** | **0.885–0.914** |

  The simplest, constant prediction does best. The templates are essentially flat over chunk rows; the row
  structure of the gain and σ adds nothing.
- **Early rows need more noise**: the first 10 rows (the executed ones) need 1.3–1.6× the noise of later rows
  (up to 1.9 in phases).
- **Linearity**: close to linear for eps ≤ 1; at eps = 3 the gain grows 1.1–2×; the gripper is strongly
  nonlinear (~10×).
- **Cross-dim coupling**: mostly < 0.15. The largest are rz → x (−0.22) and grip → x (+0.29).
- **Temporal locality**: a single-row push keeps only 8–21% of its effect on that row and ~36–49% within ±2 rows,
  so **rows cannot be steered independently**; the effect spreads smoothly to neighboring rows.

## Conclusion

Pi0's uncertainty does **not** determine how much noise is needed. A diagonal mapper with one
constant per dim reproduces the inverted templates, consistent with the `template_transfer` naive result.

<p>
<img src="../../../results/noise_action_map/row_profile/matched/analysis/01_profiles.png" width="49%" alt="row_profile matched profiles">
<img src="../../../results/noise_action_map/row_profile/libero_90_46/analysis/01_profiles.png" width="49%" alt="row_profile libero_90_46 profiles">
</p>

*Per-dim curves over chunk rows 0–49, each normalized to mean 1; grey = the 10 executed rows. Curves: σ (blue),
gain g (orange), needed noise 1/g (green), and, on the left only, the inverted dz (black) and the prediction
offset/g (dashed). Left: matched (libero_goal 0); the inverted dz has an extra spike at the first rows and is
flatter than the prediction in the middle. Right: unseen task libero_90 46 (no probe, so no dz).*

Files: [matched](../../../results/noise_action_map/row_profile/matched/analysis/summary.md), [phases](../../../results/noise_action_map/row_profile/phases/analysis/summary.md),
[libero_goal_8](../../../results/noise_action_map/row_profile/libero_goal_8/analysis/summary.md), [libero_spatial_0](../../../results/noise_action_map/row_profile/libero_spatial_0/analysis/summary.md),
[libero_90_46](../../../results/noise_action_map/row_profile/libero_90_46/analysis/summary.md)
