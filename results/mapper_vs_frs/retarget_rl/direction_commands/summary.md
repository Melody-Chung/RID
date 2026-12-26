# `retarget_rl`, direction commands only: paper FRS against the mapper, each alone and with DSRL

pi0-LIBERO, grasp the named object (3 targets x initial states 140-149, n = 30), direction-only commands, last evaluation, one RL seed per arm.

| arm | picked the named object | 95 % | evaluations over training |
|---|---:|---|---|
| pi0 alone | 3/30 = 0.10 | 0.03-0.26 | final 3 |
| plain DSRL | 12/30 = 0.40 | 0.25-0.58 | ep0 8, ep200 5, ep400 5, ep600 10, ep800 12 |
| FRS (paper) | 26/30 = 0.87 | 0.70-0.95 | final 26 |
| FRS (paper) + DSRL | 25/30 = 0.83 | 0.66-0.93 | ep0 27, ep200 14, ep400 20, ep600 25, ep800 25 |
| mapper | 27/30 = 0.90 | 0.74-0.97 | final 27 |
| mapper + DSRL | 25/30 = 0.83 | 0.66-0.93 | ep0 26, ep200 25, ep401 24, ep600 22, ep800 25 |

| | comparison (first - second) | difference | first only / second only | exact p |
|---|---|---:|---:|---:|
| primary | mapper + DSRL - FRS (paper) + DSRL | +0.00 | 4 / 4 | 1.000 |
| secondary | mapper - FRS (paper) | +0.03 | 3 / 2 | 1.000 |
| secondary | FRS (paper) + DSRL - FRS (paper) | -0.03 | 2 / 3 | 1.000 |
| secondary | mapper + DSRL - mapper | -0.07 | 3 / 5 | 0.727 |
| secondary | FRS (paper) + DSRL - plain DSRL | +0.43 | 17 / 4 | 0.007 |
| secondary | mapper + DSRL - plain DSRL | +0.43 | 15 / 2 | 0.002 |
