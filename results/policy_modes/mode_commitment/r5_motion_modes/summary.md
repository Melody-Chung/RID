# `mode_commitment` R5: pi0.5-DROID's motion modes, looked at

36 states with a real motion choice (`primitives` definition: 2-means on the 8-step hand displacement, minority >= 20 %, centres >= 2 cm apart), dev + test, 512 samples each. Robot base frame: x forward, y left, z up.

- 'along' = component of the mode difference (B - A) along the mean motion: the modes differ in how far / fast the hand goes. 'across' = the rest: the modes go different ways.
- 'bimodal' = 2-means gap along PC1 / pooled within sd, all 512 samples (a single Gaussian with K = 32 gives p99 3.96; with 512 samples the null is lower, so this is conservative for 'unimodal').

| state | split | prompt | p_B | gap cm | motion cm | along cm | across cm | across: x / y / z | angle A-B deg | bimodal ratio | human nearer |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| s42 | test | Slide the black lid off | 0.38 | 9.7 | 1.3 | +7.9 | 5.6 | +0.9 / -0.5 / +5.5 | 158 | 11.22 | A |
| s124 | test | Take the lid off the smaller pot | 0.41 | 6.0 | 3.7 | +6.0 | 0.4 | -0.2 / -0.1 / -0.3 | 8 | 5.06 | A |
| s131 | dev | Move the orange objects from the pullout table t | 0.37 | 6.6 | 7.1 | -6.6 | 0.1 | -0.0 / +0.1 / -0.1 | 2 | 4.78 | B |
| s144 | test | Move the cup to the right | 0.48 | 2.6 | 2.0 | -2.6 | 0.2 | -0.0 / +0.2 / +0.1 | 9 | 4.64 | B |
| s99 | dev | Turn the tap on and off and put the spoon in the | 0.29 | 2.2 | 2.4 | -2.2 | 0.1 | -0.0 / +0.1 / +0.0 | 5 | 4.64 | A |
| s160 | test | Put the yellow cube inside the blue cup | 0.24 | 6.3 | 8.5 | -6.3 | 0.2 | -0.2 / +0.1 / -0.1 | 3 | 4.33 | B |
| s145 | test | Move the cup to the right | 0.49 | 2.5 | 2.1 | -2.5 | 0.2 | -0.0 / +0.2 / +0.1 | 9 | 4.32 | B |
| s146 | test | Move the cup to the right | 0.46 | 2.5 | 2.2 | -2.5 | 0.2 | -0.0 / +0.2 / +0.1 | 8 | 4.31 | B |
| s128 | dev | Move the orange objects from the pullout table t | 0.35 | 5.3 | 4.0 | +5.2 | 0.5 | -0.5 / -0.2 / -0.1 | 8 | 4.11 | A |
| s104 | test | Put the marker inside the cup | 0.28 | 3.9 | 5.3 | -3.9 | 0.3 | -0.2 / +0.3 / -0.0 | 7 | 4.09 | A |
| s27 | dev | Move the pan to the right. | 0.49 | 2.5 | 1.9 | +2.5 | 0.2 | -0.2 / +0.1 / +0.0 | 12 | 3.94 | B |
| s97 | dev | Turn the tap on and off and put the spoon in the | 0.47 | 5.0 | 4.4 | -4.5 | 2.2 | +1.8 / -0.6 / +1.2 | 40 | 3.81 | B |
| s148 | test | Close the drawer | 0.30 | 4.6 | 6.3 | -4.6 | 0.8 | -0.7 / -0.5 / +0.1 | 12 | 3.74 | B |
| s140 | dev | Move the yellow mug forward | 0.44 | 5.2 | 4.5 | +5.2 | 0.6 | -0.0 / -0.2 / -0.6 | 9 | 3.69 | B |
| s150 | test | Close the drawer | 0.27 | 4.2 | 6.4 | -4.0 | 1.2 | +0.5 / -0.6 / -1.0 | 17 | 3.36 | B |
| s171 | dev | Move the faucet to the center of the sink | 0.49 | 3.1 | 2.3 | +2.7 | 1.5 | -1.4 / -0.3 / -0.4 | 49 | 3.32 | A |
| s180 | test | Take the blocks out of the gift disappointed | 0.47 | 5.9 | 5.8 | +5.8 | 1.1 | -1.0 / -0.4 / -0.0 | 14 | 3.21 | B |
| s130 | dev | Move the orange objects from the pullout table t | 0.37 | 3.5 | 4.9 | -3.4 | 0.5 | -0.4 / -0.1 / +0.2 | 8 | 3.16 | A |
| s143 | dev | Move the yellow mug forward | 0.37 | 2.9 | 5.0 | -2.9 | 0.1 | +0.0 / -0.1 / +0.0 | 2 | 3.11 | A |
| s139 | test | move one white object from the right heap to the | 0.26 | 7.0 | 8.9 | -6.2 | 3.3 | -1.4 / -0.2 / -2.9 | 34 | 3.08 | A |
| s30 | dev | Move the glass to the second row in the dishwash | 0.48 | 2.5 | 1.6 | +2.2 | 1.2 | -0.8 / +0.8 / -0.2 | 59 | 3.06 | A |
| s70 | test | Put the bread in the toaster | 0.36 | 2.5 | 5.0 | -2.4 | 0.8 | +0.6 / -0.3 / +0.4 | 11 | 3.02 | B |
| s25 | dev | Move the pan to the right. | 0.23 | 2.7 | 7.3 | -2.7 | 0.3 | -0.1 / +0.2 / +0.2 | 3 | 2.98 | A |
| s38 | test | Pick up the black object from the striped towel  | 0.21 | 2.0 | 6.4 | -1.9 | 0.6 | -0.5 / +0.4 / +0.1 | 7 | 2.96 | B |
| s165 | test | Move the pot to the top left corner of the table | 0.38 | 3.0 | 3.4 | -2.9 | 0.8 | +0.0 / -0.7 / +0.4 | 21 | 2.95 | A |
| s164 | test | Move the pot to the top left corner of the table | 0.50 | 3.5 | 3.1 | +3.4 | 0.9 | +0.0 / +0.7 / -0.5 | 23 | 2.88 | A |
| s154 | test | Turn the tap nozzle from the right to the middle | 0.46 | 2.4 | 4.1 | +0.9 | 2.2 | +0.0 / +0.7 / -2.0 | 30 | 2.87 | B |
| s67 | test | Put the  cable in the storage box | 0.44 | 4.0 | 4.4 | -3.0 | 2.6 | +2.1 / +0.5 / +1.4 | 40 | 2.81 | A |
| s58 | dev | Put the tissues in the rubbish bin. | 0.45 | 2.5 | 2.3 | +2.2 | 1.2 | -1.0 / -0.5 / +0.2 | 32 | 2.76 | A |
| s137 | test | move one white object from the right heap to the | 0.21 | 2.4 | 3.7 | -2.3 | 0.8 | +0.6 / -0.2 / +0.4 | 20 | 2.67 | A |
| s176 | test | Pick the two bottles on the stove and place them | 0.48 | 2.1 | 7.2 | +1.3 | 1.7 | +0.6 / +1.5 / -0.3 | 13 | 2.66 | A |
| s64 | test | Put the  cable in the storage box | 0.45 | 2.9 | 6.7 | -2.8 | 0.7 | +0.4 / +0.5 / +0.2 | 6 | 2.63 | B |
| s158 | dev | Pick up one small bottle from the container and  | 0.50 | 2.1 | 8.8 | +1.4 | 1.6 | +0.8 / +0.7 / -1.2 | 10 | 2.59 | B |
| s149 | test | Close the drawer | 0.34 | 2.1 | 8.3 | -2.0 | 0.8 | +0.4 / -0.5 / -0.5 | 6 | 2.53 | A |
| s126 | test | Take the lid off the smaller pot | 0.34 | 3.1 | 4.1 | -0.9 | 2.9 | +1.9 / +1.9 / -1.3 | 41 | 2.28 | A |
| s84 | dev | Take two folded white cloths out of the white bo | 0.21 | 2.4 | 3.0 | -2.4 | 0.3 | -0.2 / +0.1 / -0.3 | 16 | 0.00 | A |

## Summary

- 36 states from 23 episodes; median gap between the mode means 3.0 cm
- the modes differ mostly ACROSS the motion (different way) in 11% of states; median along 2.8 cm vs across 0.8 cm
- angle between the two modes' mean motions: median 11 deg; > 30 deg in 22%
- of the across-dominant states, the difference is mostly lateral (|y| > 0.7 of it): 25%
- clearly bimodal along PC1 (beyond the K = 32 Gaussian p99): 28%; the rest look like one elongated cloud cut in two
- the shorter mode's mean motion / the longer one's: median 0.39; below 0.5 in 69% of states (one mode goes, the other hesitates); the majority mode is the longer one in 64%
- two modes of similar size (ratio >= 0.7) going > 30 deg apart: states [126]
- the logged human motion is nearer the longer mode in 47% of states (the teleoperators themselves paused about half the time)
