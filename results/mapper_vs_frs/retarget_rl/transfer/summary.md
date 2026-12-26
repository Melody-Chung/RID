# `retarget_rl` step 2: zero-shot transfer of the task-46 policies to libero_90 46–59

Actors trained on task 46 only (step 1), loaded without retraining. Target = an object the DSRL was trained on (cream cheese, ketchup, tomato sauce) that the instruction does not name. **Covered** = its start displacement from the hand is within 3 cm of a step-1 training episode with the same object (fixed before the transfer episodes). Named lift = that object lifted > 3 cm. Eval seeds 140–149. Brackets: Wilson 95 %.

## Coverage per task

| task | scene | instruction | targets | covered |
|---|---:|---|---:|---:|
| 46 | 1 | pick up the alphabet soup and put it in the basket | 30 | 30 |
| 47 | 1 | pick up the cream cheese box and put it in the basket | 20 | 20 |
| 48 | 1 | pick up the ketchup and put it in the basket | 20 | 20 |
| 49 | 1 | pick up the tomato sauce and put it in the basket | 20 | 20 |
| 50 | 2 | pick up the alphabet soup and put it in the basket | 30 | 7 |
| 51 | 2 | pick up the butter and put it in the basket | 30 | 5 |
| 52 | 2 | pick up the milk and put it in the basket | 30 | 1 |
| 53 | 2 | pick up the orange juice and put it in the basket | 30 | 6 |
| 54 | 2 | pick up the tomato sauce and put it in the basket | 20 | 5 |
| 55 | 3 | pick up the alphabet soup and put it in the tray | 30 | 7 |
| 56 | 3 | pick up the butter and put it in the tray | 30 | 7 |
| 57 | 3 | pick up the cream cheese and put it in the tray | 20 | 6 |
| 58 | 3 | pick up the ketchup and put it in the tray | 20 | 0 |
| 59 | 3 | pick up the tomato sauce and put it in the tray | 20 | 7 |

## Named lift

| method | task 46 (training task, eval seeds) | new tasks, covered | new tasks, uncovered |
|---|---|---|---|
| pi0 alone | 0/30 (0.00; -0.00–0.11) | 2/111 (0.02; 0.00–0.06) | 28/209 (0.13; 0.09–0.19) |
| centre only (no RL) | 23/30 (0.77; 0.59–0.88) | 56/111 (0.50; 0.41–0.60) | 179/209 (0.86; 0.80–0.90) |
| plain DSRL | 2/30 (0.07; 0.02–0.21) | 1/111 (0.01; 0.00–0.05) | 23/209 (0.11; 0.07–0.16) |
| shifted-centre DSRL | 25/30 (0.83; 0.66–0.93) | 54/111 (0.49; 0.40–0.58) | 166/209 (0.79; 0.73–0.84) |
| residual RL (b_res 0.13) | 19/30 (0.63; 0.46–0.78) | 39/111 (0.35; 0.27–0.44) | 148/209 (0.71; 0.64–0.77) |

## New tasks, covered targets, by scene

| method | scene 1 | scene 2 | scene 3 |
|---|---|---|---|
| pi0 alone | 2/60 (0.03; 0.01–0.11) | 0/24 (0.00; 0.00–0.14) | 0/27 (0.00; 0.00–0.12) |
| centre only (no RL) | 42/60 (0.70; 0.57–0.80) | 7/24 (0.29; 0.15–0.49) | 7/27 (0.26; 0.13–0.45) |
| plain DSRL | 1/60 (0.02; 0.00–0.09) | 0/24 (0.00; 0.00–0.14) | 0/27 (0.00; 0.00–0.12) |
| shifted-centre DSRL | 41/60 (0.68; 0.56–0.79) | 4/24 (0.17; 0.07–0.36) | 9/27 (0.33; 0.19–0.52) |
| residual RL (b_res 0.13) | 32/60 (0.53; 0.41–0.65) | 5/24 (0.21; 0.09–0.40) | 2/27 (0.07; 0.02–0.23) |

## New tasks, covered targets, by object

| method | cream_cheese_1 | ketchup_1 | tomato_sauce_1 |
|---|---|---|---|
| pi0 alone | 0/20 (0.00; -0.00–0.16) | 0/71 (0.00; 0.00–0.05) | 2/20 (0.10; 0.03–0.30) |
| centre only (no RL) | 20/20 (1.00; 0.84–1.00) | 19/71 (0.27; 0.18–0.38) | 17/20 (0.85; 0.64–0.95) |
| plain DSRL | 0/20 (0.00; -0.00–0.16) | 0/71 (0.00; 0.00–0.05) | 1/20 (0.05; 0.01–0.24) |
| shifted-centre DSRL | 19/20 (0.95; 0.76–0.99) | 15/71 (0.21; 0.13–0.32) | 20/20 (1.00; 0.84–1.00) |
| residual RL (b_res 0.13) | 10/20 (0.50; 0.30–0.70) | 11/71 (0.15; 0.09–0.26) | 18/20 (0.90; 0.70–0.97) |

## Paired comparisons (same episodes: task, seed, target, noise stream)

| comparison | set | n | difference [95% CI] | only first succeeds | only second succeeds | p (exact) |
|---|---|---:|---|---:|---:|---:|
| shifted-centre DSRL − residual RL (b_res 0.13) | new, covered | 111 | +0.14 [+0.04, +0.23] | 24 | 9 | 0.014 |
| shifted-centre DSRL − residual RL (b_res 0.13) | new, uncovered | 209 | +0.09 [+0.02, +0.15] | 32 | 14 | 0.011 |
| shifted-centre DSRL − centre only (no RL) | new, covered | 111 | -0.02 [-0.12, +0.08] | 15 | 17 | 0.860 |
| shifted-centre DSRL − centre only (no RL) | new, uncovered | 209 | -0.06 [-0.11, -0.02] | 5 | 18 | 0.011 |
| shifted-centre DSRL − plain DSRL | new, covered | 111 | +0.48 [+0.39, +0.57] | 53 | 0 | 0.000 |
| shifted-centre DSRL − plain DSRL | new, uncovered | 209 | +0.68 [+0.62, +0.75] | 144 | 1 | 0.000 |
| centre only (no RL) − residual RL (b_res 0.13) | new, covered | 111 | +0.15 [+0.06, +0.25] | 24 | 7 | 0.003 |
| centre only (no RL) − residual RL (b_res 0.13) | new, uncovered | 209 | +0.15 [+0.09, +0.21] | 37 | 6 | 0.000 |

## Decision (DESIGN.md, step 2)

- Shifted-centre DSRL on covered new targets: 54/111 (0.49; 0.40–0.58); the step-1 bar is 0.66 (lower end of its step-1 interval).
- RL part vs centre only (paired): 15 vs 17, p = 0.860. No evidence that the RL part adds anything; what transfers is the mapper centre.
- vs residual RL (paired): 24 vs 9, p = 0.014.
