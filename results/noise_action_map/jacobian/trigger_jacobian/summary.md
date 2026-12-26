# `jacobian`, part 2: pi0 sample disagreement as a call-Astra trigger (517 states, root runs/noise_action_map/jacobian/collect)

## Disagreement by phase

| phase | states | spread cm | pc1 cm | grip split | real choice | oracle: wrong_dir | pi0: away |
|---|---:|---:|---:|---:|---:|---:|---:|
| free | 268 | 0.37 | 0.58 | 9% | 9% | 95% (n=42) | 30% (n=220) |
| near_obj | 108 | 0.38 | 0.58 | 4% | 5% | 44% (n=52) | 12% (n=56) |
| grasp | 24 | 0.39 | 0.71 | 50% | 17% | 38% (n=8) | 6% (n=16) |
| carry | 75 | 0.26 | 0.38 | 8% | 7% | 14% (n=51) | 0% (n=23) |
| place | 30 | 0.28 | 0.46 | 13% | 7% | 60% (n=20) | 0% (n=9) |
| after | 12 | 0.42 | 0.87 | 42% | 17% | 71% (n=7) | 0% (n=4) |

## Does disagreement predict that help is needed? (AUC; 0.5 = chance)

| label | subset | n | positives | spread | pc1 | grip | bimodal |
|---|---|---:|---:|---:|---:|---:|---:|
| wrong_dir | all | 180 | 50% | 0.72 | 0.68 | 0.54 | 0.48 |
| wrong_dir | free | 42 | 95% | 0.20 | 0.23 | 0.60 | 0.49 |
| wrong_dir | near_obj | 52 | 44% | 0.53 | 0.39 | 0.50 | 0.37 |
| wrong_dir | carry | 51 | 14% | 0.59 | 0.65 | 0.49 | 0.55 |
| wrong_dir | place | 20 | 60% | 0.49 | 0.46 | 0.43 | 0.49 |
| away | all | 328 | 23% | 0.37 | 0.35 | 0.43 | 0.53 |
| away | free | 220 | 30% | 0.38 | 0.35 | 0.46 | 0.51 |
| away | near_obj | 56 | 12% | 0.50 | 0.54 | 0.45 | 0.59 |
| away | grasp | 16 | 6% | 0.33 | 0.40 | 0.03 | 0.80 |
| away | carry | 23 | 0% | nan | nan | nan | nan |

Spearman(spread, oracle progress deficit) over 180 oracle states: +0.48

## Trigger simulation: call Astra at the q % most-disagreeing states (spread)

recall = share of needs-help states that get a call; random calling gives recall = q.

| label | q=10% | 20% | 30% | 50% |
|---|---:|---:|---:|---:|
| wrong_dir (base rate 50%) | 17% | 31% | 43% | 63% |
| away (base rate 23%) | 1% | 7% | 16% | 42% |
