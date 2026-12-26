# `direction_only`: steering with a direction only (no positions, no controller)

Run `runs/mapper_vs_frs/direction_only/full`. Task 46; target = another object; success = it is lifted > 3 cm. The planner gives one direction per episode, no distance; push u = s · direction every chunk. RL actors see no positions; reward is sparse (lift only).

Commands (seed 100): cream_cheese_1: -x +y (26.5 cm from the instructed object); ketchup_1: -x (30.3 cm from the instructed object); tomato_sauce_1: -y (14.9 cm from the instructed object)

## Named lift, final evaluation (Wilson 95 % CI)

| arm | all | cream_cheese_1 | ketchup_1 | tomato_sauce_1 | close error (cm, median) | steering chunks (median) | typicality |z|²/n |
|---|---|---|---|---|---:|---:|---:|
| pi0 alone | 6/90 (0.07; 0.03–0.14) | 0/30 (0.00; -0.00–0.11) | 0/30 (0.00; -0.00–0.11) | 6/30 (0.20; 0.10–0.37) | 28.6 | 9.0 | 1.0 |
| noise centre, no RL, s = 0.25 | 17/90 (0.19; 0.12–0.28) | 5/30 (0.17; 0.07–0.34) | 2/30 (0.07; 0.02–0.21) | 10/30 (0.33; 0.19–0.51) | 12.7 | 9.0 | 1.9 |
| noise centre, no RL, s = 0.5 | 1/90 (0.01; 0.00–0.06) | 1/30 (0.03; 0.01–0.17) | 0/30 (0.00; -0.00–0.11) | 0/30 (0.00; -0.00–0.11) | 20.8 | 8.0 | 3.5 |
| noise centre, no RL, s = 1 | 0/90 (0.00; 0.00–0.04) | 0/30 (0.00; -0.00–0.11) | 0/30 (0.00; -0.00–0.11) | 0/30 (0.00; -0.00–0.11) | 30.5 | 6.0 | 7.1 |
| action residual, no RL, s = 0.25 | 11/90 (0.12; 0.07–0.21) | 0/30 (0.00; -0.00–0.11) | 1/30 (0.03; 0.01–0.17) | 10/30 (0.33; 0.19–0.51) | 14.5 | 11.0 | 1.0 |
| action residual, no RL, s = 0.5 | 4/90 (0.04; 0.02–0.11) | 2/30 (0.07; 0.02–0.21) | 2/30 (0.07; 0.02–0.21) | 0/30 (0.00; -0.00–0.11) | 21.1 | 12.5 | 1.0 |
| action residual, no RL, s = 1 | 0/90 (0.00; 0.00–0.04) | 0/30 (0.00; -0.00–0.11) | 0/30 (0.00; -0.00–0.11) | 0/30 (0.00; -0.00–0.11) | 44.9 | 10.0 | 1.0 |
| **shift DSRL**, s = 0.5 | 2/90 (0.02; 0.01–0.08) | 1/30 (0.03; 0.01–0.17) | 1/30 (0.03; 0.01–0.17) | 0/30 (0.00; -0.00–0.11) | 23.5 | 17.0 | 3.8 |
| **residual RL**, s = 0.5 | 7/90 (0.08; 0.04–0.15) | 0/30 (0.00; -0.00–0.11) | 0/30 (0.00; -0.00–0.11) | 7/30 (0.23; 0.12–0.41) | 22.5 | 14.0 | 1.0 |

## RL training curves (named lift on seeds 140–149, n = 30 per point)

| arm | ep 0 | ep 201 | ep 401 | ep 600 | ep 800 |
|---|---:|---:|---:|---:|---:|
| **residual RL**, s = 0.5 | 0.03 | 0.03 | 0.07 | 0.00 | 0.07 |
| **shift DSRL**, s = 0.5 | 0.00 | 0.00 | 0.03 | 0.00 | 0.00 |

## Paired comparisons (same seed, target, noise stream)

| A | B | n | A − B | 95 % CI | only A | only B | McNemar p |
|---|---|---:|---:|---|---:|---:|---:|
| **shift DSRL**, s = 0.5 | noise centre, no RL, s = 0.5 | 90 | +0.01 | [-0.02, +0.04] | 2 | 1 | 1 |
| **residual RL**, s = 0.5 | action residual, no RL, s = 0.5 | 90 | +0.03 | [-0.03, +0.11] | 7 | 4 | 0.549 |
| **shift DSRL**, s = 0.5 | **residual RL**, s = 0.5 | 90 | -0.06 | [-0.12, +0.01] | 2 | 7 | 0.18 |
| noise centre, no RL, s = 0.25 | action residual, no RL, s = 0.25 | 90 | +0.07 | [-0.01, +0.14] | 10 | 4 | 0.18 |

Best noise arm: noise centre, no RL, s = 0.25; best action arm: action residual, no RL, s = 0.25.
