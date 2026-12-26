# `jacobian`, part 2: pi0 sample disagreement as a call-Astra trigger (1019 states, root runs/policy_modes/primitives/collect)

## Disagreement by phase

| phase | states | spread cm | pc1 cm | grip split | real choice | oracle: wrong_dir | pi0: away |
|---|---:|---:|---:|---:|---:|---:|---:|
| free | 577 | 0.35 | 0.55 | 15% | 11% | 96% (n=90) | 26% (n=474) |
| near_obj | 215 | 0.39 | 0.63 | 4% | 7% | 45% (n=87) | 18% (n=127) |
| grasp | 35 | 0.40 | 0.68 | 49% | 17% | 38% (n=16) | 11% (n=19) |
| carry | 127 | 0.25 | 0.38 | 6% | 4% | 14% (n=97) | 4% (n=28) |
| place | 46 | 0.28 | 0.45 | 15% | 7% | 56% (n=36) | 0% (n=9) |
| after | 19 | 0.40 | 0.71 | 26% | 11% | 64% (n=14) | 0% (n=4) |

## Does disagreement predict that help is needed? (AUC; 0.5 = chance)

| label | subset | n | positives | spread | pc1 | grip | bimodal |
|---|---|---:|---:|---:|---:|---:|---:|
| wrong_dir | all | 340 | 51% | 0.74 | 0.71 | 0.55 | 0.53 |
| wrong_dir | free | 90 | 96% | 0.34 | 0.29 | 0.49 | 0.30 |
| wrong_dir | near_obj | 87 | 45% | 0.51 | 0.47 | 0.50 | 0.46 |
| wrong_dir | grasp | 16 | 38% | 0.37 | 0.35 | 0.92 | 0.38 |
| wrong_dir | carry | 97 | 14% | 0.63 | 0.69 | 0.49 | 0.60 |
| wrong_dir | place | 36 | 56% | 0.47 | 0.43 | 0.43 | 0.49 |
| away | all | 661 | 22% | 0.39 | 0.36 | 0.42 | 0.50 |
| away | free | 474 | 26% | 0.41 | 0.39 | 0.43 | 0.49 |
| away | near_obj | 127 | 18% | 0.30 | 0.30 | 0.44 | 0.54 |
| away | grasp | 19 | 11% | 0.15 | 0.21 | 0.06 | 0.71 |
| away | carry | 28 | 4% | 0.74 | 0.56 | 0.33 | 0.56 |

Spearman(spread, oracle progress deficit) over 340 oracle states: +0.49

## Trigger simulation: call Astra at the q % most-disagreeing states (spread)

recall = share of needs-help states that get a call; random calling gives recall = q.

| label | q=10% | 20% | 30% | 50% |
|---|---:|---:|---:|---:|
| wrong_dir (base rate 51%) | 17% | 33% | 44% | 66% |
| away (base rate 22%) | 5% | 14% | 21% | 43% |
