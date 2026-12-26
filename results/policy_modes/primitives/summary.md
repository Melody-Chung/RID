# `primitives` primitive analysis (1019 states, horizon 8 steps)

## A. Are primitives selectable by noise?
- States where pi0's samples carry more than one primitive: 382/1019 (37%); median share of the majority primitive 100%
- Most common competing pairs: [('approach vs away', 67), ('away vs approach', 63), ('away vs idle', 56), ('descend vs away', 42), ('idle vs away', 27), ('descend vs grasp', 16), ('grasp vs away', 15), ('approach vs idle', 13)]
- By task/driver (states, multi): {'33/oracle': [71, 40], '33/pi0': [228, 82], '46/oracle': [117, 30], '46/pi0': [223, 104], '58/oracle': [152, 46], '58/pi0': [228, 80]}
- Label counts over all samples: {'away': 11346, 'approach': 8373, 'idle': 1150, 'grasp': 1241, 'descend': 5330, 'lift': 1261, 'carry': 2358, 'lower': 1092, 'release': 457}
- REAL choices (minority >= 20% and groups >= 2 cm apart or different gripper): 41/1019 (4%); pairs [('grasp vs away', 8), ('away vs grasp', 7), ('grasp vs approach', 6), ('away vs approach', 4), ('approach vs away', 4), ('descend vs grasp', 4), ('release vs lower', 2), ('release vs away', 1)]

## B. Local structure of pi0's samples (hand displacement over the horizon)
- PC1 standard deviation: median 0.54 cm, p90 1.05 cm; PC1 explains 70% of the variance (median)
- |cos(PC1, mean motion)| median 0.85; PC1 along the motion (|cos|>0.8) at 55% of moving states; mean motion median 4.5 cm

## C. Global primitive directions in noise (within-state contrasts)
- features `early7`: leave-one-state-out accuracy 0.52 vs majority baseline 0.79 (n=12224)
  - approach: 156 states, split-half cos 0.71, mean pairwise cos 0.04
  - away: 276 states, split-half cos 0.61, mean pairwise cos 0.02
  - carry: 16 states, split-half cos 0.57, mean pairwise cos 0.29
  - descend: 54 states, split-half cos 0.96, mean pairwise cos 0.38
  - grasp: 51 states, split-half cos 0.82, mean pairwise cos 0.42
  - idle: 113 states, split-half cos 0.67, mean pairwise cos 0.01
  - lift: 12 states, split-half cos 0.87, mean pairwise cos 0.51
  - lower: 20 states, split-half cos 0.96, mean pairwise cos 0.31
  - release: 15 states, split-half cos 0.87, mean pairwise cos 0.50
- features `full`: leave-one-state-out accuracy 0.48 vs majority baseline 0.79 (n=12224)
  - approach: 156 states, split-half cos 0.05, mean pairwise cos 0.00
  - away: 276 states, split-half cos 0.01, mean pairwise cos 0.00
  - carry: 16 states, split-half cos -0.01, mean pairwise cos -0.00
  - descend: 54 states, split-half cos 0.04, mean pairwise cos 0.01
  - grasp: 51 states, split-half cos 0.09, mean pairwise cos 0.01
  - idle: 113 states, split-half cos 0.14, mean pairwise cos 0.00
  - lift: 12 states, split-half cos 0.02, mean pairwise cos 0.00
  - lower: 20 states, split-half cos 0.01, mean pairwise cos 0.01
  - release: 15 states, split-half cos 0.20, mean pairwise cos 0.01
