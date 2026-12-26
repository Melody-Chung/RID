# How far along the chunk does a push last?

**In short.** The displacement grows linearly with the executed steps, rows far apart can carry different directions in one chunk, and success does not depend much on how many steps are executed.

## Run

```bash
bash experiments/noise_action_map/chunk_horizon/run.sh
```

## Question

Can one 50-step noise chunk do different things? How many steps (k) should be executed? How many
rows should the noise analysis use?

## Design

50 states, α = 0.25; the 6 translations plus 4 segmented prompts `+x>+z`, `+z>+x`, `+x>-x`, `+y>-y`
(first direction on the first 5 rows, second direction after). Every branch executes 50 steps open loop with
per-step trajectories. The unmodified pi0 is also evaluated at k ∈ {1, 5, 10, 25, 50} executed steps per chunk,
10 episodes each.

## Results

- **5a segments**: each segment's action has cos 1.000 with its own direction and 0 or −1 (opposite) with the other;
  the robot hits 94–100% after inversion.
- **5b executed steps**: displacement grows about linearly (~0.28 cm/step): 2.86 cm at k=10, 14.1 cm at k=50
  (hit 97%). Inversion and direct are nearly identical; every row of the inverted chunk differs from the prompt
  by ~1%.

  | k (executed steps per chunk) | 1 | 5 | 10 | 25 | 50 |
  |---|---:|---:|---:|---:|---:|
  | Baseline success | 80% | 100% | 90% | 80% | 90% |

- **5c analysis length**: using only `dz[:k]`, k=1 gives the highest same-direction cosine (0.945), falling to
  0.795 at k=50; classification is 100% for every k.

## Conclusion

One chunk can carry segments in different directions, and the amount of steering grows linearly
with executed steps. Baseline success is insensitive to k (10 episodes per setting; the differences are within
noise). The noise pattern is most concentrated in the first rows.

<img src="../../../results/noise_action_map/chunk_horizon/analysis/01_k_curves.png" width="70%" alt="chunk_horizon k curves">

*Hit rate and displacement along / sideways to the requested direction vs executed steps k.*

Files: [analysis](../../../results/noise_action_map/chunk_horizon/analysis/summary.md), eval: [k1](../../../results/noise_action_map/chunk_horizon/eval_k1/summary.md) / [k5](../../../results/noise_action_map/chunk_horizon/eval_k5/summary.md) /
[k10](../../../results/noise_action_map/chunk_horizon/eval_k10/summary.md) / [k25](../../../results/noise_action_map/chunk_horizon/eval_k25/summary.md) / [k50](../../../results/noise_action_map/chunk_horizon/eval_k50/summary.md)
