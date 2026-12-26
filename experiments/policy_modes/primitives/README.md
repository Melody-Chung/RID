# Are primitives written in the noise?

**In short.** No. At 96 % of the states all of pi0's samples carry the same primitive (approach, descend, grasp, lift …); the noise mostly sets how far the hand goes along the same motion.

## Run

```bash
bash experiments/policy_modes/primitives/run.sh
```

## Question

Pi0 does more than move along an axis: it approaches, descends, grasps, lifts, carries and releases.
If those primitives were regions or directions in noise space, choosing a primitive would mean choosing noise.

## Design

- Tasks 58, 46, 33; 6 episodes per task and driver: **oracle** (the `vlm_planner` oracle on top of pi0, covers every
  phase) and **pi0 alone** (pi0's natural states, failures included). 1019 states.
- At each chunk boundary K = 32 noises are decoded; each sample's first 8 steps get a geometric primitive label
  (approach, descend, grasp, lift, carry, lower, release, away, idle).
- A: how often a state's samples carry more than one primitive. B: PCA of the samples' hand displacements per
  state. C: within-state contrasts (mean z of samples with primitive p minus the state mean), split-half
  consistency, and leave-one-state-out decoding of the primitive from the noise.

## Results

- **A, selectable by noise?** 37% of states have more than one label among their samples, but at the median state
  the majority label holds 100% of them. A **real choice** (minority ≥ 20% and groups ≥ 2 cm apart or a different
  gripper sign) exists at only **41 / 1019 states (4%)**, mostly grasp vs approach / away.
- **B, local structure**: the samples' first principal component has sd 0.54 cm (median, p90 1.05) over 8 steps,
  explains 70% of the variance, and lies along the mean motion (\|cos\| 0.85).
- **C, global directions**: decoding the primitive from the executed noise block (rows 0–9, dims 0–6) at
  held-out states reaches 0.52, below the majority baseline 0.79. Some contrasts are reproducible across data
  halves (split-half cos: descend / lower 0.96, lift / release 0.87, grasp 0.82), but their mean pairwise cosine
  across states is only 0.01–0.51: the direction depends on the state. With all 32 dims nothing is consistent
  (split-half ≤ 0.2).

## Conclusion

The observation fixes the primitive; noise mainly sets how far and how fast pi0 goes within it,
except at rare decision points (4%) around the grasp. Unlike the single-axis directions of `direction_templates`, primitives are
not global noise directions.

Files: [summary.md](../../../results/policy_modes/primitives/summary.md), [summary.json](../../../results/policy_modes/primitives/summary.json). Raw samples are local in `runs/policy_modes/primitives/collect/`.
