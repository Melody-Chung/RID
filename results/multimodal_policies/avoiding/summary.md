# `avoiding`: noise steering against an action residual when crossing between routes is punished (D3IL Avoiding)

96 human demonstrations (24 routes; replayed in the simulator: success 1.00); state input; flow policy of 19 M parameters; chunk 16, 5 executed. Values are means over 3 training seeds.

## Part A: does the policy work, and does it keep a second way at a state?

Second way = share of fresh noises, drawn at the decision point, that pass the row through another gap than the same episode did before.

| training steps | policies | success alone | collisions | routes among 100 episodes (of 24) | route entropy | second way, early: row 1 / 2 / 3 | second way, late: row 1 / 2 / 3 | sd of the 5-step x move over noises, early (cm): row 1 / 2 / 3 | noise share of that move |
|---:|---:|---:|---:|---:|---:|---|---|---|---|
| 2,000 | 3 | 0.91 | 0.09 | 21.7 | 0.93 | 0.54 / 0.07 / 0.19 | 0.00 / 0.00 / 0.10 | 1.03 / 0.52 / 0.38 | 1.00 / 0.02 / 0.03 |
| 5,000 | 3 | 0.97 | 0.03 | 23.7 | 0.95 | 0.53 / 0.03 / 0.09 | 0.00 / 0.00 / 0.07 | 0.90 / 0.22 / 0.26 | 1.00 / 0.01 / 0.01 |
| 10,000 | 3 | 0.98 | 0.02 | 23.3 | 0.94 | 0.52 / 0.00 / 0.02 | 0.00 / 0.00 / 0.02 | 0.64 / 0.08 / 0.09 | 1.00 / 0.00 / 0.00 |
| 20,000 | 3 | 0.98 | 0.02 | 23.3 | 0.94 | 0.47 / 0.00 / 0.02 | 0.00 / 0.00 / 0.01 | 0.57 / 0.04 / 0.04 | 1.00 / 0.00 / 0.00 |
| 40,000 | 3 | 1.00 | 0.00 | 22.7 | 0.93 | 0.43 / 0.00 / 0.01 | 0.00 / 0.00 / 0.00 | 0.56 / 0.01 / 0.01 | 1.00 / 0.00 / 0.00 |

- G1 (success ≥ 0.8) and G2 (second way at the early decision points ≥ 0.25): part B runs on **2,000 steps** (latest step that passes; G2 applied to all rows).

## Part B: 2,000 training steps (the step chosen by the gates)

3 policies, 300 paired episodes each (3 rows × 2 timings × 50 noise streams). Main metric: the commanded gap is taken AND the goal is reached without a collision.

| arm | **all** | per seed | early | late | commanded gap taken | collision | peak hand speed (cm / step) | peak lag desired − actual (cm) | distance to the policy's own chunks (cm; its own samples: 0.08) | noise size z²/n |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| policy alone, same noise | **0.00** | 0.00 / 0.00 / 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | – | – | – | – |
| policy alone, new noise | **0.11** | 0.11 / 0.13 / 0.10 | 0.19 | 0.03 | 0.12 | 0.06 | 1.6 | 2.4 | 0.08 | 0.99 |
| noise push (≤ 2 sigma) | **0.20** | 0.19 / 0.21 / 0.19 | 0.38 | 0.01 | 0.21 | 0.08 | 1.6 | 2.5 | 0.09 | 0.99 |
| noise push, any size | **0.26** | 0.26 / 0.22 / 0.29 | 0.42 | 0.09 | 0.29 | 0.36 | 1.7 | 2.8 | 0.56 | 1.74 |
| random push | **0.02** | 0.02 / 0.02 / 0.02 | 0.04 | 0.00 | 0.02 | 0.03 | 1.6 | 2.4 | 0.08 | 0.99 |
| best of 8 | **0.23** | 0.24 / 0.25 / 0.19 | 0.41 | 0.04 | 0.24 | 0.09 | 1.6 | 2.5 | 0.10 | 1.02 |
| matched residual | **0.02** | 0.03 / 0.03 / 0.02 | 0.04 | 0.01 | 0.03 | 0.20 | 1.6 | 2.6 | 0.87 | 0.95 |
| residual, jump | **0.30** | 0.29 / 0.33 / 0.27 | 0.38 | 0.22 | 0.39 | 0.59 | 4.2 | 11.8 | 11.63 | 0.95 |
| residual, ramp | **0.32** | 0.32 / 0.29 / 0.33 | 0.50 | 0.13 | 0.35 | 0.37 | 1.9 | 3.6 | 3.00 | 0.95 |
| residual, controller | **0.59** | 0.56 / 0.58 / 0.64 | 0.77 | 0.42 | 0.70 | 0.40 | 2.9 | 5.9 | 4.76 | 0.95 |
| **best residual** | **0.59** | 0.56 / 0.58 / 0.64 | 0.77 | 0.42 | 0.70 | 0.40 | 2.9 | 5.9 | 4.76 | 0.95 |

Main metric per row and timing:

| arm | row 1, early | row 2, early | row 3, early | row 1, late | row 2, late | row 3, late |
|---|---:|---:|---:|---:|---:|---:|
| policy alone, new noise | 0.41 | 0.04 | 0.13 | 0.00 | 0.01 | 0.08 |
| noise push (≤ 2 sigma) | 0.94 | 0.05 | 0.15 | 0.00 | 0.01 | 0.03 |
| best of 8 | 0.93 | 0.05 | 0.27 | 0.00 | 0.00 | 0.13 |
| residual, jump | 0.62 | 0.21 | 0.29 | 0.14 | 0.15 | 0.36 |
| residual, ramp | 0.87 | 0.29 | 0.35 | 0.01 | 0.16 | 0.23 |
| residual, controller | 0.83 | 0.63 | 0.84 | 0.07 | 0.46 | 0.72 |
| **best residual** | 0.83 | 0.63 | 0.84 | 0.07 | 0.46 | 0.72 |

Tuned on calibration streams (strength, variant: one chunk = `first`, until the row is passed = `pass`):

| seed | timing | noise push | noise, any size | jump | ramp | controller | matched | best of 8 | best residual |
|---|---|---|---|---|---|---|---|---|---|
| 0 | early | 1.5 sigma (pass) | 4 sigma (pass) | 5 cm (pass) | 10 cm (first) | 1.25 cm/step (pass) | 1.16 cm (pass) | pass | ctrl |
| 0 | late | 0.5 sigma (pass) | 6 sigma (first) | 14 cm (first) | 10 cm (first) | 5 cm/step (pass) | 0.382 cm (pass) | pass | ctrl |
| 1 | early | 1.5 sigma (pass) | 3 sigma (pass) | 10 cm (first) | 10 cm (first) | 2.5 cm/step (pass) | 1.16 cm (pass) | pass | ctrl |
| 1 | late | 2 sigma (pass) | 4 sigma (pass) | 14 cm (first) | 3 cm (first) | 5 cm/step (pass) | 0.967 cm (pass) | pass | ctrl |
| 2 | early | 2 sigma (pass) | 6 sigma (first) | 7.5 cm (pass) | 7.5 cm (first) | 5 cm/step (pass) | 1.52 cm (pass) | pass | ctrl |
| 2 | late | 0.5 sigma (pass) | 6 sigma (first) | 14 cm (first) | 7.5 cm (first) | 5 cm/step (pass) | 0.371 cm (pass) | pass | ctrl |

Paired differences of the main metric in points (95 % interval over seed × stream units; per seed in brackets):

| comparison | all | early | late |
|---|---|---|---|
| noise - best_resid | -40 (-43 to -36) [-37 / -37 / -45] | -39 (-43 to -34) [-33 / -37 / -45] | -40 (-44 to -37) [-40 / -37 / -45] |
| noise_any - best_resid | -33 (-37 to -30) [-30 / -35 / -35] | -34 (-39 to -29) [-30 / -36 / -37] | -33 (-37 to -28) [-29 / -35 / -34] |
| best8 - noise | +3 (+1 to +5) [+5 / +4 / +0] | +3 (+0 to +6) [+7 / +5 / -2] | +3 (+1 to +4) [+3 / +3 / +2] |
| best8 - best_resid | -36 (-40 to -33) [-32 / -33 / -45] | -35 (-40 to -30) [-27 / -32 / -47] | -38 (-41 to -34) [-37 / -33 / -43] |
| noise - matched | +17 (+15 to +19) [+16 / +18 / +17] | +34 (+31 to +37) [+33 / +34 / +35] | +0 (-1 to +2) [-1 / +2 / +0] |
| noise - random | +18 (+16 to +19) [+18 / +18 / +17] | +34 (+31 to +37) [+35 / +34 / +34] | +1 (+0 to +2) [+0 / +3 / +0] |
| noise - new | +9 (+6 to +11) [+9 / +8 / +9] | +19 (+15 to +23) [+19 / +17 / +20] | -2 (-3 to -0) [-1 / -2 / -1] |

**By the rule of section 5: the residual is the better knob.**

## Part B: 40,000 training steps (final policies)

3 policies, 300 paired episodes each (3 rows × 2 timings × 50 noise streams). Main metric: the commanded gap is taken AND the goal is reached without a collision.

| arm | **all** | per seed | early | late | commanded gap taken | collision | peak hand speed (cm / step) | peak lag desired − actual (cm) | distance to the policy's own chunks (cm; its own samples: 0.01) | noise size z²/n |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| policy alone, same noise | **0.00** | 0.00 / 0.00 / 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | – | – | – | – |
| policy alone, new noise | **0.08** | 0.07 / 0.09 / 0.07 | 0.15 | 0.00 | 0.08 | 0.01 | 1.6 | 2.3 | 0.01 | 0.99 |
| noise push (≤ 2 sigma) | **0.15** | 0.14 / 0.15 / 0.15 | 0.29 | 0.00 | 0.15 | 0.00 | 1.6 | 2.3 | 0.01 | 0.98 |
| noise push, any size | **0.17** | 0.17 / 0.17 / 0.17 | 0.34 | 0.00 | 0.17 | 0.00 | 1.6 | 2.2 | 0.02 | 1.89 |
| random push | **0.03** | 0.03 / 0.02 / 0.04 | 0.06 | 0.00 | 0.03 | 0.00 | 1.6 | 2.3 | 0.01 | 0.98 |
| best of 8 | **0.16** | 0.15 / 0.16 / 0.16 | 0.31 | 0.00 | 0.16 | 0.00 | 1.6 | 2.3 | 0.01 | 1.03 |
| matched residual | **0.03** | 0.03 / 0.03 / 0.03 | 0.05 | 0.00 | 0.03 | 0.01 | 1.6 | 2.3 | 0.04 | 0.95 |
| residual, jump | **0.26** | 0.33 / 0.23 / 0.22 | 0.36 | 0.16 | 0.36 | 0.55 | 3.8 | 9.6 | 8.52 | 0.95 |
| residual, ramp | **0.29** | 0.31 / 0.26 / 0.29 | 0.48 | 0.09 | 0.31 | 0.39 | 1.8 | 3.1 | 2.24 | 0.95 |
| residual, controller | **0.55** | 0.56 / 0.53 / 0.56 | 0.83 | 0.27 | 0.64 | 0.40 | 3.0 | 5.8 | 5.57 | 0.95 |
| **best residual** | **0.55** | 0.56 / 0.53 / 0.56 | 0.83 | 0.27 | 0.64 | 0.40 | 3.0 | 5.8 | 5.57 | 0.95 |

Main metric per row and timing:

| arm | row 1, early | row 2, early | row 3, early | row 1, late | row 2, late | row 3, late |
|---|---:|---:|---:|---:|---:|---:|
| policy alone, new noise | 0.43 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 |
| noise push (≤ 2 sigma) | 0.87 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| best of 8 | 0.93 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 |
| residual, jump | 0.63 | 0.19 | 0.26 | 0.09 | 0.11 | 0.29 |
| residual, ramp | 0.95 | 0.17 | 0.33 | 0.00 | 0.13 | 0.15 |
| residual, controller | 0.94 | 0.68 | 0.86 | 0.11 | 0.27 | 0.44 |
| **best residual** | 0.94 | 0.68 | 0.86 | 0.11 | 0.27 | 0.44 |

Tuned on calibration streams (strength, variant: one chunk = `first`, until the row is passed = `pass`):

| seed | timing | noise push | noise, any size | jump | ramp | controller | matched | best of 8 | best residual |
|---|---|---|---|---|---|---|---|---|---|
| 0 | early | 2 sigma (pass) | 6 sigma (pass) | 14 cm (first) | 7.5 cm (first) | 5 cm/step (pass) | 0.201 cm (pass) | pass | ctrl |
| 0 | late | 0.5 sigma (first) | 0.5 sigma (first) | 10 cm (first) | 3 cm (first) | 5 cm/step (first) | 0.0422 cm (first) | first | ctrl |
| 1 | early | 1.5 sigma (pass) | 6 sigma (pass) | 7.5 cm (first) | 5 cm (first) | 5 cm/step (pass) | 0.239 cm (pass) | pass | ctrl |
| 1 | late | 0.5 sigma (first) | 6 sigma (pass) | 5 cm (pass) | 5 cm (first) | 1.25 cm/step (pass) | 0.0141 cm (first) | first | ctrl |
| 2 | early | 2 sigma (pass) | 6 sigma (first) | 7.5 cm (pass) | 7.5 cm (first) | 2.5 cm/step (pass) | 0.264 cm (pass) | pass | ctrl |
| 2 | late | 0.5 sigma (first) | 0.5 sigma (first) | 14 cm (first) | 10 cm (first) | 5 cm/step (pass) | 0.00759 cm (first) | first | ctrl |

Paired differences of the main metric in points (95 % interval over seed × stream units; per seed in brackets):

| comparison | all | early | late |
|---|---|---|---|
| noise - best_resid | -40 (-44 to -37) [-43 / -38 / -41] | -54 (-58 to -50) [-59 / -57 / -45] | -27 (-32 to -23) [-27 / -19 / -37] |
| noise_any - best_resid | -38 (-41 to -35) [-39 / -36 / -39] | -49 (-52 to -45) [-52 / -53 / -42] | -27 (-32 to -23) [-27 / -19 / -37] |
| best8 - noise | +1 (+0 to +3) [+2 / +1 / +1] | +2 (-0 to +5) [+3 / +2 / +2] | +0 (+0 to +1) [+1 / +1 / +0] |
| best8 - best_resid | -39 (-42 to -36) [-41 / -36 / -40] | -51 (-55 to -47) [-56 / -55 / -43] | -27 (-31 to -22) [-26 / -18 / -37] |
| noise - matched | +12 (+10 to +13) [+11 / +12 / +12] | +24 (+21 to +26) [+23 / +24 / +25] | -0 (-1 to +0) [-1 / +0 / +0] |
| noise - random | +11 (+10 to +13) [+11 / +13 / +11] | +23 (+20 to +25) [+21 / +25 / +21] | +0 (+0 to +0) [+0 / +0 / +0] |
| noise - new | +7 (+5 to +9) [+7 / +6 / +8] | +14 (+11 to +18) [+14 / +14 / +15] | -0 (-1 to +0) [+0 / -1 / +0] |

**By the rule of section 5: the residual is the better knob.**

## Sanity

- same noise twice, policy output: max difference 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
- base episode run twice (the simulator's reset keeps ~1 mm of history): same route in 1.00, 1.00, 1.00, 1.00, 1.00, 1.00 of the streams; only streams with the same route and success both times are used
- a command of strength 0 against the base episode, max path difference (mm): 0.33, 0.12, 3.26, 0.09, 1.89, 0.05
- agreement of the noise direction between states (median cosine): 0.18, 0.81, 0.09, 0.81, 0.19, 0.80

![](fig_modes.png)

![](fig_steer.png)

![](fig_paths.png)
