# retarget_rl step 1: DSRL with a shifted centre (pi0-LIBERO, libero_90 task 46, "grasp that other object")

pi0 is told to pick up the alphabet soup. The target is one of the other objects (cream cheese, ketchup, tomato sauce), at its start position (standing in for a VLM). Named lift = that object lifted > 3 cm. Eval: initial states 140-149 × 3 targets, deterministic actor, fixed noise streams. Training: 800 episodes per arm on initial states 100-129. Typicality |z|²/n over the 7 action dims: 1 ± 0.05 for N(0, I). OOD share = fraction of steering chunks whose centre was moved (the needed push exceeded the actor's range b = 1.0).

Sanity: determinism 0, frs_own_chunk_recon_abs 0.0104, frs_noise_to_noise_abs 0.043, frs_own_chunk_inverted_typ 0.343, frs_offset_kept 0.682, mapper_offset_kept 1.45, frs_offset_typ 1.11, mapper_offset_typ 3.13

Run folder per arm: pi0 alone: dsrl, centre only (no RL): dsrl, plain DSRL (original noise, push ≤ 1): dsrl, shifted-centre DSRL (proposed): dsrl, residual RL (same controller): dsrl_res013, FRS centre only (no RL): dsrl_frs, FRS-centre DSRL: dsrl_frs

FRS arms: same gate and actor inputs as the shifted-centre arms; when the push is out of the actor's range the centre is FRS (pi0's chunk + the controller's x/y offset, inverted with 10-step reverse Euler, padding dims from the original noise) instead of the noise mapper. frs_offset_kept / mapper_offset_kept = share of an asked 0.5-unit x/y offset that each centre delivers over the first 8 steps (median of 8 noises).

## Final eval

| method | named lift (95% CI) | median close error (cm) | closes | typicality | OOD share | mean return |
|---|---|---:|---:|---:|---:|---:|
| pi0 alone (final) | 0.00 (0/30; -0.00–0.11) | 29.1 | 28/30 | 1.01 | 0.00 | -0.37 |
| centre only (no RL) (final) | 0.77 (23/30; 0.59–0.88) | 0.9 | 29/30 | 5.79 | 0.90 | 9.47 |
| FRS centre only (no RL) (final) | 0.90 (27/30; 0.74–0.97) | 1.5 | 28/30 | 1.90 | 0.87 | 10.69 |
| plain DSRL (original noise, push ≤ 1) (ep800) | 0.07 (2/30; 0.02–0.21) | 22.5 | 30/30 | 1.23 | 0.00 | 0.51 |
| shifted-centre DSRL (proposed) (ep800) | 0.83 (25/30; 0.66–0.93) | 1.0 | 28/30 | 4.50 | 0.87 | 10.11 |
| FRS-centre DSRL (ep800) | 0.73 (22/30; 0.56–0.86) | 1.7 | 29/30 | 2.05 | 0.86 | 8.96 |
| residual RL (same controller) (ep800) | 0.63 (19/30; 0.46–0.78) | 2.0 | 30/30 | 1.02 | 0.00 | 8.07 |

## Eval over training (named lift, n per point)

| method | ep0 | ep200 | ep201 | ep400 | ep401 | ep600 | ep800 |
|---|---|---|---|---|---|---|---|
| plain DSRL (original noise, push ≤ 1) | 0.10 (30) | 0.10 (30) | - | - | 0.17 (30) | 0.07 (30) | 0.07 (30) |
| shifted-centre DSRL (proposed) | 0.80 (30) | 0.70 (30) | - | - | 0.73 (30) | 0.80 (30) | 0.83 (30) |
| FRS-centre DSRL | 0.90 (30) | 0.50 (30) | - | 0.57 (30) | - | 0.73 (30) | 0.73 (30) |
| residual RL (same controller) | 0.73 (30) | - | 0.63 (30) | 0.37 (30) | - | 0.13 (30) | 0.63 (30) |

## Per target (final eval, named lift)

| method | cream_cheese_1 | ketchup_1 | tomato_sauce_1 |
|---|---|---|---|
| pi0 alone | 0/10 | 0/10 | 0/10 |
| centre only (no RL) | 10/10 | 3/10 | 10/10 |
| FRS centre only (no RL) | 10/10 | 7/10 | 10/10 |
| plain DSRL (original noise, push ≤ 1) | 0/10 | 0/10 | 2/10 |
| shifted-centre DSRL (proposed) | 10/10 | 5/10 | 10/10 |
| FRS-centre DSRL | 10/10 | 5/10 | 7/10 |
| residual RL (same controller) | 10/10 | 1/10 | 8/10 |

## Decision (DESIGN.md rule)

- shifted-centre DSRL vs plain DSRL: better (CIs do not overlap)
- shifted-centre DSRL vs centre only: not separable (0.83 vs 0.77, CIs overlap)
- shifted-centre DSRL vs residual RL: not separable (0.83 vs 0.63, CIs overlap)
- FRS-centre DSRL vs shifted-centre (mapper) DSRL: not separable (0.73 vs 0.83, CIs overlap)
- FRS-centre DSRL vs plain DSRL: better (CIs do not overlap)
- FRS centre only vs mapper centre only: not separable (0.90 vs 0.77, CIs overlap)

## Paired on the same eval episodes (exact McNemar)

residual, no RL = hybrid_gripper res_xy on the same (initial state, target) pairs: 27/30.

| A | B | A only | B only | shared episodes | p |
|---|---|---:|---:|---:|---:|
| FRS centre only (no RL) | centre only (no RL) | 5 | 1 | 30 | 0.219 |
| FRS centre only (no RL) | residual, no RL (hybrid_gripper res_xy) | 1 | 1 | 30 | 1.000 |
| FRS-centre DSRL | FRS centre only (no RL) | 0 | 5 | 30 | 0.062 |
| FRS-centre DSRL | shifted-centre DSRL (proposed) | 1 | 4 | 30 | 0.375 |
| shifted-centre DSRL (proposed) | residual, no RL (hybrid_gripper res_xy) | 1 | 3 | 30 | 0.625 |
| residual RL (same controller) | residual, no RL (hybrid_gripper res_xy) | 0 | 8 | 30 | 0.008 |

