# Direction templates: what an action direction looks like in the noise

**In short.** Every action dimension has its own noise dimension: the change of noise that produces a push along action dimension *d* sits in noise dimension *d*, is the same across states (96 % classification), and adds up for composite directions.

## Run

```bash
bash experiments/noise_action_map/direction_templates/run_elements.sh        # 14 element directions, writes the probe other experiments use
bash experiments/noise_action_map/direction_templates/run_composites.sh      # pairs of directions
bash experiments/noise_action_map/direction_templates/run_single_state.sh
```

The constants of the noise mapper ([`rid/mapper.py`](../../../rid/mapper.py)) are read from this probe; a copy is in [`rid/assets/pi0_libero_mapper.json`](../../../rid/assets/pi0_libero_mapper.json).

## Element directions

### Question

Once single-DOF actions (±x, ±y, ±z, ±rx, ±ry, ±rz, ±g) are inverted into noise, is there a pattern
that is consistent across states?

### Design

- 50 states × 14 directions × α ∈ {0.25, 0.5}, editors direct and FlowDAgger: 1400 cases.
- Analysis of `dz = z_dir − z_none`: PCA, same- / different-direction cross-state cosine, leave-one-episode-out
  nearest-centroid classification, and the mean dz of each direction per noise dim. By default only the 7 action
  dims of the noise; `analysis_all32/` uses all 32.
- `project_*`: PCA on translation / rotation / all, and 7-D → 3-D projections (PCA, the noise dims directly,
  a linear readout), scored by R² on held-out episodes.
- `single_state/`: at one state (t=0, t=30), α swept over 0.02–0.5, plus 200 N(0,I) samples decoded and
  executed: direction noise against the Gaussian prior.
- `prior_*`: dz of all 50 states with the prior's 1σ / 2σ circles.

### Results

- **Control**: 13 directions hit 100% after inversion (action MSE ~1e-5 to 5e-5). `-g` is a no-op in 98% of
  cases because the gripper is already open at these states.
- **Consistent across states**: same-direction cosine **0.79**, different directions −0.05; classification
  **96.1%** (chance 7.1%). With all 32 dims: cosine 0.51, accuracy 95.9%.
- **Near diagonal**: editing action dim d mostly changes noise dim d (diagonal +2.3 to +4.8). The larger couplings:
  +x into rz (+0.92), +rz into x (+0.55), −y into rz (+0.51).
- **Projections**: reading noise dims x/y/z directly (no fit) gives translation R² **0.96–0.98** and 100% direction
  accuracy; the same for rotation (R² ~0.97). PCA over all 14 directions explains translation with R² of only
  0.02–0.24, because rotation and gripper take the top components.
- **Single state vs the prior**:
  - At α = 0.02 the inverted noise already sits **~6.8σ** from `z_none`; at α = 0.5, ~26–30σ. No α lands inside
    1σ / 2σ.
  - The 200 Gaussian samples move the hand ~0.6–0.8 cm (an α = 0.25 edit ~3 cm). Their |cos| with any direction's
    dz has median 0.03, the same as random vectors.

### Conclusion

Direction noise has a stable, separable structure that is almost exactly the diagonal "noise
dim d ↔ action dim d". Inversion, however, pushes the noise far from the prior, away from where pi0 normally
samples.

<p>
<img src="../../../results/noise_action_map/direction_templates/elements/analysis/01_pca_inv_flowdagger.png" width="49%" alt="direction_templates PCA">
<img src="../../../results/noise_action_map/direction_templates/elements/analysis/02_cosine_and_dims_inv_flowdagger.png" width="49%" alt="direction_templates cosine and dims">
</p>

*Left: PCA of dz for the 14 directions. Right: cross-state cosine matrix and mean dz of each direction per noise
dim (the diagonal structure).*

<p>
<img src="../../../results/noise_action_map/direction_templates/elements/project_translation/03_proj3d.png" width="49%" alt="direction_templates translation 3-D projection">
<img src="../../../results/noise_action_map/direction_templates/elements/prior_all/01_pca2d_prior.png" width="49%" alt="direction_templates clusters vs Gaussian prior">
</p>

*Left: 7-D → 3-D projections of the translation directions. Right: direction dz over all 50 states with the
Gaussian prior's 1σ / 2σ circles.*

<p>
<img src="../../../results/noise_action_map/direction_templates/elements/single_state/analysis/02_pca2d_t000.png" width="49%" alt="direction_templates single state PCA">
<img src="../../../results/noise_action_map/direction_templates/elements/single_state/analysis/04_behaviour_t000.png" width="49%" alt="direction_templates Gaussian sample behaviour">
</p>

*Single state t=0. Left: direction noise at each α against prior samples. Right: hand motion produced by Gaussian
samples vs direction edits.*

Files: [analysis](../../../results/noise_action_map/direction_templates/elements/analysis/summary.md), [analysis_all32](../../../results/noise_action_map/direction_templates/elements/analysis_all32/summary.md),
[project_translation](../../../results/noise_action_map/direction_templates/elements/project_translation/summary.md), [project_rotation](../../../results/noise_action_map/direction_templates/elements/project_rotation/summary.md),
[project_all](../../../results/noise_action_map/direction_templates/elements/project_all/summary.md), [single_state](../../../results/noise_action_map/direction_templates/elements/single_state/analysis/summary.md)

## Composite directions

### Question

Is the noise of a composite direction (e.g. up-right = `+x+z`) the sum of the element noises?

### Design

50 states, α = 0.25. Elements +x, −x, +y, +z, −z, +g; composites +x+z, −x+z, +x−z, +x+y, +y+z, +z+g.
Compares `cos(dz_ab, dz_a + dz_b)` with a control `cos(dz_ab, dz_a + dz_c)` (c unrelated), and fits
`dz_ab ≈ w_a dz_a + w_b dz_b` by least squares. `project3d/` draws the chunk-averaged 7-D dz as 3-D parallelograms.

### Results

| Composite | cos(sum) per state | Control | Norm ratio \|dz_ab\|/\|sum\| | Weights w | Template cos | Action cos |
|---|---:|---:|---:|---|---:|---:|
| +x+z | 0.919 | 0.402 | 0.86 | (0.83, 0.75) | 0.996 | 0.999 |
| −x+z | 0.949 | 0.486 | 0.88 | (0.87, 0.80) | 0.998 | 0.999 |
| +x−z | 0.930 | 0.530 | 0.85 | (0.85, 0.72) | 0.996 | 0.999 |
| +x+y | 0.927 | 0.449 | 0.83 | (0.76, 0.78) | 0.997 | 0.999 |
| +y+z | 0.929 | 0.490 | 0.89 | (0.88, 0.76) | 0.993 | 0.999 |
| +z+g | 0.972 | 0.306 | 0.99 | (0.88, 0.99) | 0.997 | 1.000 |

Every composite hits 100%. The chunk-averaged 7-D dz has cos 0.996–1.000 with the sum.

### Conclusion

Noise space is **roughly additive**: the direction matches almost exactly, but the composite's
norm is only ~0.85 of the sum. A "discounted sum": adding element noises directly overshoots slightly.

<p>
<img src="../../../results/noise_action_map/direction_templates/composites/project3d/02_parallelograms.png" width="49%" alt="direction_templates (composites) parallelograms">
<img src="../../../results/noise_action_map/direction_templates/composites/analysis/01_composite_inv_flowdagger.png" width="49%" alt="direction_templates (composites) composite PCA">
</p>

*Left: dz_a, dz_b, dz_a + dz_b and the measured dz_ab per composite (3-D parallelograms). Right: elements,
composites and sums in one PCA plane.*

Files: [analysis](../../../results/noise_action_map/direction_templates/composites/analysis/summary.md), [project3d](../../../results/noise_action_map/direction_templates/composites/project3d/summary.md)
