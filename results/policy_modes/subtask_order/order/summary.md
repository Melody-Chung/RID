# `subtask_order` step 0: which object does the policy pick first on order-free libero_10 tasks?

pi0-LIBERO / pi0.5-LIBERO alone, re-planning every 8 steps; 8 noise streams per initial state. First lift = first movable object raised > 3 cm. Both orders = at least one stream picks each object first; strong = the rarer object is picked first in >= 2 of 8 streams.

## pi0

**Decision rule**: STOP: 2/120 initial states show both orders (<= 10 %).

| task | objects (named first → second) | states with both orders | strong (minority ≥ 2/8) | first lift, pooled | no lift | follows the sentence order | first approach = first lift | success |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 0 | soup → tomato sauce | 1/20 | 1/20 | soup 149, tomato sauce 2 | 9/160 | 0.99 | 0.93 | 0.90 |
| 1 | cream cheese → butter | 0/20 | 0/20 | cream cheese 159, butter 0 | 1/160 | 1.00 | 1.00 | 0.98 |
| 4 | white mug → yellow-white mug | 0/20 | 0/20 | white mug 160, yellow-white mug 0 | 0/160 | 1.00 | 1.00 | 0.89 |
| 6 | white mug → pudding | 0/20 | 0/20 | white mug 160, pudding 0 | 0/160 | 1.00 | 1.00 | 0.79 |
| 7 | soup → cream cheese | 1/20 | 1/20 | soup 158, cream cheese 2 | 0/160 | 0.99 | 0.99 | 0.97 |
| 8 | moka pot 1 → moka pot 2 | 0/20 | 0/20 | moka pot 1 0, moka pot 2 141 | 19/160 | 0.00 | 0.94 | 0.38 |

Per initial state (first lifts per object of 8 streams, named-first object first; '·' = no lift):

- task 0: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 6/0·2  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 6/0·2  16: 8/0  17: 7/0·1  18: 2/2·4  19: 8/0
- task 1: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 8/0  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 7/0·1  18: 8/0  19: 8/0
- task 4: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 8/0  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 8/0  18: 8/0  19: 8/0
- task 6: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 8/0  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 8/0  18: 8/0  19: 8/0
- task 7: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 6/2  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 8/0  18: 8/0  19: 8/0
- task 8: 0: 0/8  1: 0/7·1  2: 0/6·2  3: 0/8  4: 0/7·1  5: 0/7·1  6: 0/8  7: 0/8  8: 0/8  9: 0/7·1  10: 0/8  11: 0/8  12: 0/3·5  13: 0/8  14: 0/8  15: 0/8  16: 0/8  17: 0/4·4  18: 0/4·4  19: 0/8

## pi0.5

**Decision rule**: STOP: 0/120 initial states show both orders (<= 10 %).

| task | objects (named first → second) | states with both orders | strong (minority ≥ 2/8) | first lift, pooled | no lift | follows the sentence order | first approach = first lift | success |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 0 | soup → tomato sauce | 0/20 | 0/20 | soup 158, tomato sauce 0 | 2/160 | 1.00 | 0.95 | 0.94 |
| 1 | cream cheese → butter | 0/20 | 0/20 | cream cheese 160, butter 0 | 0/160 | 1.00 | 1.00 | 1.00 |
| 4 | white mug → yellow-white mug | 0/20 | 0/20 | white mug 160, yellow-white mug 0 | 0/160 | 1.00 | 1.00 | 0.97 |
| 6 | white mug → pudding | 0/20 | 0/20 | white mug 160, pudding 0 | 0/160 | 1.00 | 1.00 | 0.97 |
| 7 | soup → cream cheese | 0/20 | 0/20 | soup 160, cream cheese 0 | 0/160 | 1.00 | 1.00 | 0.99 |
| 8 | moka pot 1 → moka pot 2 | 0/20 | 0/20 | moka pot 1 0, moka pot 2 160 | 0/160 | 0.00 | 0.95 | 0.78 |

Per initial state (first lifts per object of 8 streams, named-first object first; '·' = no lift):

- task 0: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 8/0  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 8/0  18: 6/0·2  19: 8/0
- task 1: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 8/0  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 8/0  18: 8/0  19: 8/0
- task 4: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 8/0  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 8/0  18: 8/0  19: 8/0
- task 6: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 8/0  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 8/0  18: 8/0  19: 8/0
- task 7: 0: 8/0  1: 8/0  2: 8/0  3: 8/0  4: 8/0  5: 8/0  6: 8/0  7: 8/0  8: 8/0  9: 8/0  10: 8/0  11: 8/0  12: 8/0  13: 8/0  14: 8/0  15: 8/0  16: 8/0  17: 8/0  18: 8/0  19: 8/0
- task 8: 0: 0/8  1: 0/8  2: 0/8  3: 0/8  4: 0/8  5: 0/8  6: 0/8  7: 0/8  8: 0/8  9: 0/8  10: 0/8  11: 0/8  12: 0/8  13: 0/8  14: 0/8  15: 0/8  16: 0/8  17: 0/8  18: 0/8  19: 0/8

## Sanity

- pi0 libero_10_0: same noise twice 0, batched decoder vs backend 0; objects ['alphabet_soup_1', 'tomato_sauce_1']
- pi0 libero_10_1: same noise twice 0, batched decoder vs backend 0; objects ['cream_cheese_1', 'butter_1']
- pi0 libero_10_4: same noise twice 0, batched decoder vs backend 0; objects ['white_yellow_mug_1', 'porcelain_mug_1']
- pi0 libero_10_6: same noise twice 0, batched decoder vs backend 0; objects ['chocolate_pudding_1', 'porcelain_mug_1']
- pi0 libero_10_7: same noise twice 0, batched decoder vs backend 0; objects ['alphabet_soup_1', 'cream_cheese_1']
- pi0 libero_10_8: same noise twice 0, batched decoder vs backend 0; objects ['moka_pot_1', 'moka_pot_2']
- pi0.5 libero_10_0: same noise twice 0, batched decoder vs backend 0; objects ['alphabet_soup_1', 'tomato_sauce_1']
- pi0.5 libero_10_1: same noise twice 0, batched decoder vs backend 0; objects ['cream_cheese_1', 'butter_1']
- pi0.5 libero_10_4: same noise twice 0, batched decoder vs backend 0; objects ['white_yellow_mug_1', 'porcelain_mug_1']
- pi0.5 libero_10_6: same noise twice 0, batched decoder vs backend 0; objects ['chocolate_pudding_1', 'porcelain_mug_1']
- pi0.5 libero_10_7: same noise twice 0, batched decoder vs backend 0; objects ['alphabet_soup_1', 'cream_cheese_1']
- pi0.5 libero_10_8: same noise twice 0, batched decoder vs backend 0; objects ['moka_pot_1', 'moka_pot_2']
