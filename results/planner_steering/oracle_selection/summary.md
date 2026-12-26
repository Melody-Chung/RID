# `oracle_selection`: how much of pi0's failure can be fixed by choosing its noise?

Oracle = at every 8-step chunk, try each candidate in the simulator (its chunk, then pi0 alone for the look-ahead), keep the best by a ground-truth score. Not a method: it measures the room for any noise-space selector. Success out of n initial states (seeds 100-109).

| arm | task 46 | task 58 | pooled |
|---|---:|---:|---:|
| pi0 alone | 2/10 | 0/10 | 2/20 |
| any of 8 pi0 runs | 6/10 | 0/10 | 6/20 |
| oracle, no look-ahead | 5/10 | - | 5/10 |
| oracle over noise | 10/10 | 0/10 | 10/20 |
| oracle over residuals | 8/10 | 0/10 | 8/20 |

**Decision rule**: ROOM FROM SEARCH, NOT NOISE: both oracles >= pi0 + 6, within 3 of each other.

## Per initial state

| task | seed | pi0 | runs of 8 that succeed | oracle over noise | oracle over residuals | oracle, no look-ahead |
|---|---|---|---:|---|---|---|
| 46 | 100 | no | 0/8 | yes | yes | no |
| 46 | 101 | no | 0/8 | yes | yes | yes |
| 46 | 102 | no | 3/8 | yes | yes | yes |
| 46 | 103 | no | 1/8 | yes | yes | no |
| 46 | 104 | no | 0/8 | yes | yes | no |
| 46 | 105 | no | 0/8 | yes | no | no |
| 46 | 106 | no | 1/8 | yes | no | yes |
| 46 | 107 | yes | 4/8 | yes | yes | yes |
| 46 | 108 | yes | 8/8 | yes | yes | yes |
| 46 | 109 | no | 1/8 | yes | yes | no |
| 58 | 100 | no | 0/8 | no | no | - |
| 58 | 101 | no | 0/8 | no | no | - |
| 58 | 102 | no | 0/8 | no | no | - |
| 58 | 103 | no | 0/8 | no | no | - |
| 58 | 104 | no | 0/8 | no | no | - |
| 58 | 105 | no | 0/8 | no | no | - |
| 58 | 106 | no | 0/8 | no | no | - |
| 58 | 107 | no | 0/8 | no | no | - |
| 58 | 108 | no | 0/8 | no | no | - |
| 58 | 109 | no | 0/8 | no | no | - |

## How much the choice matters per chunk

changed = the oracle picked a candidate other than candidate 0 (pi0's own draw, or the unmodified chunk for residuals); stage jump = the best candidate reaches a later stage (holding / success) than candidate 0; gain = best − candidate 0 score within the same stage (≈ cm closer to the goal at the end of the look-ahead).

| arm | phase | chunks | changed | stage jump | gain median | score spread median |
|---|---|---:|---:|---:|---:|---:|
| oracle over noise | far from object | 533 | 0.88 | 0.00 | 0.56 | 1.57 |
| oracle over noise | near object | 128 | 0.87 | 0.07 | 0.50 | 2.52 |
| oracle over noise | holding | 68 | 0.62 | 0.13 | 0.08 | 0.92 |
| oracle over noise | all | 729 | 0.85 | 0.02 | 0.52 | 1.68 |
| oracle over residuals | far from object | 562 | 0.94 | 0.00 | 0.41 | 1.03 |
| oracle over residuals | near object | 170 | 0.92 | 0.03 | 0.42 | 1.68 |
| oracle over residuals | holding | 58 | 0.62 | 0.10 | 0.11 | 0.48 |
| oracle over residuals | all | 790 | 0.92 | 0.01 | 0.39 | 1.07 |
| oracle, no look-ahead | far from object | 76 | 0.88 | 0.00 | 0.28 | 0.71 |
| oracle, no look-ahead | near object | 266 | 0.84 | 0.00 | 0.26 | 0.85 |
| oracle, no look-ahead | holding | 37 | 0.78 | 0.03 | 0.20 | 0.52 |
| oracle, no look-ahead | all | 379 | 0.84 | 0.00 | 0.25 | 0.77 |

## Where failures sit (failed episodes)

| arm | knocked before any hold | never reached the object | reached, never held | held, not placed |
|---|---:|---:|---:|---:|
| pi0 alone | 0 | 15 | 2 | 1 |
| oracle over residuals | 0 | 11 | 1 | 0 |
| oracle, no look-ahead | 2 | 1 | 2 | 0 |
| oracle over noise | 1 | 9 | 0 | 0 |

## Sanity

- libero_90_46: same noise twice → max action difference 0; batched decoder vs backend 0; snapshot replay 0
- libero_90_58: same noise twice → max action difference 0; batched decoder vs backend 0; snapshot replay 0
- workers' hand positions after each committed chunk: max disagreement 0 m
- executed noise |z|²/n (median over episodes; prior 1 ± 0.076): pass8 1.001, oracle_noise 1.000, oracle_resid 0.993, greedy_noise 1.004
- median seconds per episode (pass8 = all 8 streams): pass8 87, oracle_noise 364, oracle_resid 369, greedy_noise 113
