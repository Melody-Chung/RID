# `vlm_command`-once-weak, post hoc: split by the weak model's answer on the residual route

| info | starts | answer (residual route) | n | noise | residual | π0 alone | Astra's residual | only noise / only residual | p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| positions | far | none | 24 | 16/24 = 0.67 | 8/24 = 0.33 | 8/24 = 0.33 | 11/24 = 0.46 | 8 / 0 | 0.00781 |
| positions | far | close | 24 | 16/24 = 0.67 | 15/24 = 0.62 | 14/24 = 0.58 | 17/24 = 0.71 | 3 / 2 | 1 |
| images only | far | none | 16 | 12/16 = 0.75 | 9/16 = 0.56 | 9/16 = 0.56 | 12/16 = 0.75 | 3 / 0 | 0.25 |
| images only | far | close | 32 | 20/32 = 0.62 | 17/32 = 0.53 | 13/32 = 0.41 | 18/32 = 0.56 | 7 / 4 | 0.549 |
| positions | all | none | 29 | 20/29 = 0.69 | 10/29 = 0.34 | 10/29 = 0.34 | 15/29 = 0.52 | 10 / 0 | 0.00195 |
| positions | all | close | 43 | 32/43 = 0.74 | 30/43 = 0.70 | 23/43 = 0.53 | 33/43 = 0.77 | 5 / 3 | 0.727 |
| images only | all | none | 19 | 14/19 = 0.74 | 10/19 = 0.53 | 10/19 = 0.53 | 14/19 = 0.74 | 4 / 0 | 0.125 |
| images only | all | close | 53 | 38/53 = 0.72 | 33/53 = 0.62 | 23/53 = 0.43 | 34/53 = 0.64 | 11 / 6 | 0.332 |

Timing of the residual `close`, far starts:

| commander | info | n close | start step, median [quartiles] | hand above object then, median (cm) | still > 5 cm above | closed on nothing |
|---|---|---:|---|---:|---:|---:|
| weak | positions | 24 | 24 [20, 25] | 3.9 | 3/24 = 0.12 | 6/24 = 0.25 |
| weak | images only | 32 | 20 [20, 26] | 4.1 | 9/32 = 0.28 | 9/32 = 0.28 |
| Astra | positions | 48 | 24 [20, 28] | 4.0 | 2/48 = 0.04 | 11/48 = 0.23 |
| Astra | images only | 48 | 20 [18, 24] | 4.0 | 10/48 = 0.21 | 10/48 = 0.21 |

Noise route: the weak model's answers are [('close', 0)]; same success on every start as the scripted `close` at step 0: True.
