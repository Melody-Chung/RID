# `go_or_hold` A: accuracy of Astra's call by interface (pi0.5-DROID go / hold states)

35 states, 22 episodes. Error = distance to the human's displacement over the next 8 steps. The human goes in 46%; Astra (N1) says go in 91%.

| arm | error cm, mean | median | same side as the human (go / hold) | angle to the human when the human goes, deg | Mahalanobis to the policy |
|---|---:|---:|---:|---:|---:|
| policy alone | 4.13 | 3.11 | 0.60 | 24 | 1.4 |
| always go (noise) | 4.61 | 3.39 | 0.46 | 21 | 1.4 |
| always hold (noise) | 4.10 | 2.87 | 0.54 | 26 | 1.6 |
| N1 bit -> noise | 4.51 | 3.39 | 0.49 | 21 | 1.4 |
| N4 pick of 4 -> noise | 4.10 | 2.89 | 0.60 | 20 | 1.3 |
| random of the 4 | 4.20 | 2.88 | 0.64 | 24 | 1.3 |
| R3 correction -> residual | 4.63 | 3.65 | 0.49 | 17 | 1.9 |
| R2 vector -> residual | 5.42 | 4.58 | 0.54 | 26 | 6.5 |
| R1s bit -> residual x2.5 / x0 | 8.31 | 8.21 | 0.49 | 20 | 6.7 |
| R1m bit -> residual +3 cm along the policy mean / x0 | 5.53 | 4.65 | 0.57 | 20 | 3.0 |
| no motion | 4.85 | 3.92 | 0.54 | nan | 2.7 |

Paired error difference, first minus second (negative = the first is better); interval and p from a bootstrap over episodes.

| first | second | role | mean difference cm | 95 % interval | p | first better at |
|---|---|---|---:|---|---:|---:|
| N1 bit -> noise | R3 correction -> residual | PRIMARY | -0.12 | -0.78 to +0.65 | 0.702 | 60% |
| N4 pick of 4 -> noise | R3 correction -> residual | secondary | -0.53 | -1.02 to +0.01 | 0.056 | 60% |
| N1 bit -> noise | R1m bit -> residual +3 cm along the policy mean / x0 | secondary | -1.02 | -1.96 to +0.01 | 0.052 | 66% |
| N1 bit -> noise | R1s bit -> residual x2.5 / x0 | extra | -3.80 | -5.63 to -2.00 | 0.000 | 77% |
| N1 bit -> noise | R2 vector -> residual | extra | -0.91 | -1.87 to +0.06 | 0.065 | 57% |
| N1 bit -> noise | policy alone | extra | +0.37 | -0.10 to +0.82 | 0.130 | 49% |
| N4 pick of 4 -> noise | random of the 4 | extra | -0.10 | -0.68 to +0.35 | 0.735 | 49% |
| R3 correction -> residual | policy alone | extra | +0.49 | -0.15 to +1.05 | 0.138 | 40% |

Astra: 140 calls, median 11 s, 2.6 M tokens.
