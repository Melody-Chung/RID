# `hybrid_gripper`: position by action residual, gripper by noise

Run `runs/mapper_vs_frs/hybrid_gripper/full`. Success = the named object (not the instructed one) lifted > 3 cm. Tasks [46, 47, 48, 49]; all arms see the same (seed, object, noise stream).

## Named lift (Wilson 95 % CI)

| arm | all | task 46 | task 47 | task 48 | task 49 |
|---|---|---|---|---|---|
| noise xy, pi0 gripper (`retarget_rl` centre only) | 107/150 (0.71; 0.64–0.78) | 65/90 (0.72; 0.62–0.80) | 9/20 (0.45; 0.26–0.66) | 20/20 (1.00; 0.84–1.00) | 13/20 (0.65; 0.43–0.82) |
| noise xy, noise gripper | 104/150 (0.69; 0.62–0.76) | 69/90 (0.77; 0.67–0.84) | 11/20 (0.55; 0.34–0.74) | 14/20 (0.70; 0.48–0.85) | 10/20 (0.50; 0.30–0.70) |
| noise xy, action gripper | 91/150 (0.61; 0.53–0.68) | 65/90 (0.72; 0.62–0.80) | 7/20 (0.35; 0.18–0.57) | 9/20 (0.45; 0.26–0.66) | 10/20 (0.50; 0.30–0.70) |
| shift DSRL (`retarget_rl` RL, noise) | 111/150 (0.74; 0.66–0.80) | 70/90 (0.78; 0.68–0.85) | 10/20 (0.50; 0.30–0.70) | 20/20 (1.00; 0.84–1.00) | 11/20 (0.55; 0.34–0.74) |
| action xy, pi0 gripper | 122/150 (0.81; 0.74–0.87) | 75/90 (0.83; 0.74–0.90) | 16/20 (0.80; 0.58–0.92) | 18/20 (0.90; 0.70–0.97) | 13/20 (0.65; 0.43–0.82) |
| action xy, action gripper | 47/150 (0.31; 0.24–0.39) | 36/90 (0.40; 0.30–0.50) | 10/20 (0.50; 0.30–0.70) | 0/20 (0.00; -0.00–0.16) | 1/20 (0.05; 0.01–0.24) |
| residual RL (`retarget_rl` RL, action) | 93/150 (0.62; 0.54–0.69) | 61/90 (0.68; 0.58–0.77) | 9/20 (0.45; 0.26–0.66) | 16/20 (0.80; 0.58–0.92) | 7/20 (0.35; 0.18–0.57) |
| **action xy, noise gripper (hybrid)** | 122/150 (0.81; 0.74–0.87) | 77/90 (0.86; 0.77–0.91) | 14/20 (0.70; 0.48–0.85) | 19/20 (0.95; 0.76–0.99) | 12/20 (0.60; 0.39–0.78) |
| action xy, noise gripper, near push only | 121/150 (0.81; 0.74–0.86) | 78/90 (0.87; 0.78–0.92) | 14/20 (0.70; 0.48–0.85) | 18/20 (0.90; 0.70–0.97) | 11/20 (0.55; 0.34–0.74) |

## By object (all tasks)

| arm | cream_cheese_1 | ketchup_1 | tomato_sauce_1 |
|---|---|---|---|
| noise xy, pi0 gripper (`retarget_rl` centre only) | 49/50 (0.98; 0.90–1.00) | 12/50 (0.24; 0.14–0.37) | 46/50 (0.92; 0.81–0.97) |
| noise xy, noise gripper | 50/50 (1.00; 0.93–1.00) | 12/50 (0.24; 0.14–0.37) | 42/50 (0.84; 0.71–0.92) |
| noise xy, action gripper | 48/50 (0.96; 0.87–0.99) | 11/50 (0.22; 0.13–0.35) | 32/50 (0.64; 0.50–0.76) |
| shift DSRL (`retarget_rl` RL, noise) | 49/50 (0.98; 0.90–1.00) | 14/50 (0.28; 0.17–0.42) | 48/50 (0.96; 0.87–0.99) |
| action xy, pi0 gripper | 43/50 (0.86; 0.74–0.93) | 30/50 (0.60; 0.46–0.72) | 49/50 (0.98; 0.90–1.00) |
| action xy, action gripper | 8/50 (0.16; 0.08–0.29) | 3/50 (0.06; 0.02–0.16) | 36/50 (0.72; 0.58–0.83) |
| residual RL (`retarget_rl` RL, action) | 40/50 (0.80; 0.67–0.89) | 9/50 (0.18; 0.10–0.31) | 44/50 (0.88; 0.76–0.94) |
| **action xy, noise gripper (hybrid)** | 46/50 (0.92; 0.81–0.97) | 27/50 (0.54; 0.40–0.67) | 49/50 (0.98; 0.90–1.00) |
| action xy, noise gripper, near push only | 43/50 (0.86; 0.74–0.93) | 28/50 (0.56; 0.42–0.69) | 50/50 (1.00; 0.93–1.00) |

## How episodes end

| arm | lifted | closed ≤ 5 cm, nothing lifted | closed > 5 cm | never closed | other object lifted | close xy error (cm, median) | hand height above object at close (cm, median) | typicality |z|²/n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| noise xy, pi0 gripper (`retarget_rl` centre only) | 107 | 33 | 9 | 1 | 0 | 1.1 | 0.8 | 5.9 |
| noise xy, noise gripper | 104 | 34 | 11 | 1 | 0 | 1.4 | 0.8 | 6.3 |
| noise xy, action gripper | 91 | 57 | 0 | 2 | 0 | 1.3 | 6.4 | 6.5 |
| shift DSRL (`retarget_rl` RL, noise) | 111 | 32 | 2 | 5 | 0 | 1.1 | - | 4.7 |
| action xy, pi0 gripper | 122 | 18 | 2 | 8 | 0 | 0.9 | 0.6 | 1.0 |
| action xy, action gripper | 47 | 102 | 0 | 0 | 1 | 1.5 | 17.4 | 1.0 |
| residual RL (`retarget_rl` RL, action) | 93 | 51 | 3 | 3 | 0 | 1.6 | - | 1.0 |
| **action xy, noise gripper (hybrid)** | 122 | 20 | 5 | 2 | 1 | 1.0 | 0.7 | 1.2 |
| action xy, noise gripper, near push only | 121 | 21 | 4 | 4 | 0 | 0.9 | 0.7 | 1.2 |

## Paired comparisons with the hybrid (`res_gnoise`)

| other arm | n | hybrid − other | 95 % CI (bootstrap) | only hybrid | only other | McNemar p |
|---|---:|---:|---|---:|---:|---:|
| noise xy, pi0 gripper (`retarget_rl` centre only) | 150 | +0.10 | [+0.03, +0.17] | 23 | 8 | 0.0107 |
| noise xy, noise gripper | 150 | +0.12 | [+0.05, +0.19] | 24 | 6 | 0.00143 |
| noise xy, action gripper | 150 | +0.21 | [+0.13, +0.29] | 39 | 8 | 5.54e-06 |
| shift DSRL (`retarget_rl` RL, noise) | 150 | +0.07 | [-0.01, +0.15] | 25 | 14 | 0.108 |
| action xy, pi0 gripper | 150 | +0.00 | [-0.07, +0.07] | 13 | 13 | 1 |
| action xy, action gripper | 150 | +0.50 | [+0.42, +0.58] | 76 | 1 | 1.03e-21 |
| residual RL (`retarget_rl` RL, action) | 150 | +0.19 | [+0.12, +0.27] | 35 | 6 | 4.87e-06 |
| action xy, noise gripper, near push only | 150 | +0.01 | [-0.06, +0.07] | 12 | 11 | 1 |

## Decision

- Best noise-only arm: shift DSRL (`retarget_rl` RL, noise) (111/150); hybrid 122/150, paired p = 0.108.
- Best action-only arm: action xy, pi0 gripper (122/150); paired p = 1.
- **The hybrid does not beat both** (rule: paired p < 0.05 against each).
- Gripper through the noise vs through the action, both with action xy: +0.50 (p = 1.03e-21).

## Reproduction of `retarget_rl` (same episodes)

| arm | n | same lift | close point within 0.5 cm |
|---|---:|---:|---:|
| centre_only | 90 | 1.00 | 1.00 |
| shift_dsrl | 90 | 1.00 | 0.99 |
| residual_rl | 90 | 1.00 | 1.00 |
