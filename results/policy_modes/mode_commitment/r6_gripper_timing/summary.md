# `mode_commitment` R6: are the gripper modes the same switch at a different time?

Gripper-split states: the first-8-step gripper command splits the samples (minority >= 20 %). 'now' = samples that switch the gripper within the first 8 steps, 'later' = the others. tau = first chunk step whose command is the other gripper state. Arm motion = translation actions (env units; LIBERO dims x y z, DROID first 3 joint velocities).

| model | states (close / open) | tau of 'now' (median step) | 'later' samples that switch inside the chunk (median share) | states where >= 80 % of 'later' switch in the chunk | states where <= 20 % do | delay later - now (median, IQR) | arm difference, same step / aligned at the switch | aligned smaller |
|---|---|---:|---:|---:|---:|---|---|---:|
| pi0-LIBERO (chunk 50) | 27 (9 / 18) | 2 | 100% | 100% | 0% | 2.0 ([2.0, 3.0]) | 0.048 / 0.0425773351798997 (n=27) | 0.5555555555555556 |
| pi0.5-DROID (chunk 15) | 19 (10 / 9) | 0 | 93% | 68% | 16% | 5.5 ([4.0, 6.0]) | 0.018 / 0.02280793974984522 (n=19) | 0.47368421052631576 |

Is the switch time bimodal or a continuum cut at the 8-step threshold?

- pi0-LIBERO: largest empty stretch between switch times in a state, median 1 step(s) (5 of 27 states have a gap >= 4 steps); p10-p90 range of switch times 4 steps; arm speed over the first 8 steps 'now' 0.286 vs 'later' 0.298 (env units)
- pi0.5-DROID: largest empty stretch between switch times in a state, median 3 step(s) (5 of 19 states have a gap >= 4 steps); p10-p90 range of switch times 10 steps; arm speed over the first 8 steps 'now' 0.180 vs 'later' 0.157 (env units)

## Per state

| model | state | kind | share now | tau now | tau later | later switch in chunk | delay | arm same step | arm aligned |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| pi0-LIBERO | libero_90_33/oracle101/t56 | open | 0.53 | 1 | 5 | 1.00 | 4 | 0.029 | 0.091 |
| pi0-LIBERO | libero_90_33/oracle102/t8 | open | 0.44 | 0 | 0 | 1.00 | 0 | 0.016 | 0.018 |
| pi0-LIBERO | libero_90_33/oracle102/t24 | open | 0.78 | 0 | 4 | 1.00 | 4 | 0.042 | 0.109 |
| pi0-LIBERO | libero_90_33/oracle102/t32 | open | 0.44 | 0 | 3 | 1.00 | 3 | 0.089 | 0.117 |
| pi0-LIBERO | libero_90_33/pi0100/t104 | close | 0.50 | 2 | 4 | 1.00 | 2 | 0.029 | 0.032 |
| pi0-LIBERO | libero_90_33/pi0100/t192 | open | 0.34 | 2 | 5 | 1.00 | 3 | 0.107 | 0.056 |
| pi0-LIBERO | libero_90_33/pi0100/t200 | open | 0.47 | 2 | 6 | 1.00 | 4 | 0.158 | 0.056 |
| pi0-LIBERO | libero_90_33/pi0102/t200 | open | 0.72 | 1 | 4 | 1.00 | 3 | 0.081 | 0.026 |
| pi0-LIBERO | libero_90_46/oracle100/t180 | open | 0.75 | 1 | 4 | 1.00 | 3 | 0.051 | 0.036 |
| pi0-LIBERO | libero_90_46/oracle101/t116 | open | 0.78 | 2 | 4 | 1.00 | 2 | 0.062 | 0.028 |
| pi0-LIBERO | libero_90_46/oracle102/t108 | open | 0.44 | 2 | 4 | 1.00 | 2 | 0.053 | 0.020 |
| pi0-LIBERO | libero_90_46/pi0100/t184 | open | 0.38 | 0 | 0 | 1.00 | 0 | 0.084 | 0.108 |
| pi0-LIBERO | libero_90_46/pi0100/t288 | close | 0.69 | 2 | 4 | 1.00 | 2 | 0.066 | 0.054 |
| pi0-LIBERO | libero_90_46/pi0102/t136 | close | 0.22 | 2 | 6 | 1.00 | 4 | 0.084 | 0.071 |
| pi0-LIBERO | libero_90_46/pi0102/t240 | close | 0.41 | 0 | 0 | 1.00 | 0 | 0.039 | 0.060 |
| pi0-LIBERO | libero_90_58/oracle100/t120 | close | 0.62 | 2 | 4 | 1.00 | 2 | 0.026 | 0.011 |
| pi0-LIBERO | libero_90_58/oracle102/t116 | open | 0.25 | 3 | 5 | 1.00 | 2 | 0.033 | 0.058 |
| pi0-LIBERO | libero_90_58/pi0100/t56 | close | 0.69 | 2 | 4 | 1.00 | 2 | 0.050 | 0.015 |
| pi0-LIBERO | libero_90_58/pi0100/t128 | open | 0.78 | 1 | 4 | 1.00 | 3 | 0.026 | 0.037 |
| pi0-LIBERO | libero_90_58/pi0100/t232 | open | 0.66 | 2 | 4 | 1.00 | 2 | 0.047 | 0.045 |
| pi0-LIBERO | libero_90_58/pi0101/t120 | close | 0.34 | 0 | 0 | 1.00 | 0 | 0.027 | 0.043 |
| pi0-LIBERO | libero_90_58/pi0101/t160 | open | 0.38 | 2 | 4 | 1.00 | 2 | 0.020 | 0.052 |
| pi0-LIBERO | libero_90_58/pi0101/t184 | close | 0.69 | 2 | 4 | 1.00 | 2 | 0.057 | 0.016 |
| pi0-LIBERO | libero_90_58/pi0101/t272 | open | 0.44 | 1 | 5 | 1.00 | 4 | 0.062 | 0.041 |
| pi0-LIBERO | libero_90_58/pi0102/t144 | open | 0.66 | 3 | 4 | 1.00 | 1 | 0.038 | 0.014 |
| pi0-LIBERO | libero_90_58/pi0102/t216 | close | 0.59 | 2 | 5 | 1.00 | 3 | 0.048 | 0.015 |
| pi0-LIBERO | libero_90_58/pi0102/t248 | open | 0.31 | 3 | 4 | 1.00 | 1 | 0.040 | 0.056 |
| pi0.5-DROID | droid_s3 | open | 0.73 | 0 | 6 | 1.00 | 6 | 0.013 | 0.005 |
| pi0.5-DROID | droid_s19 | open | 0.73 | 0 | 5 | 1.00 | 5 | 0.122 | 0.014 |
| pi0.5-DROID | droid_s23 | close | 0.78 | 1 | 4 | 1.00 | 3 | 0.013 | 0.004 |
| pi0.5-DROID | droid_s28 | close | 0.20 | 0 | inf | 0.14 | 1 | 0.007 | 0.014 |
| pi0.5-DROID | droid_s29 | close | 0.50 | 0 | 12 | 0.53 | 6 | 0.019 | 0.023 |
| pi0.5-DROID | droid_s30 | close | 0.28 | 0 | inf | 0.33 | 7 | 0.022 | 0.028 |
| pi0.5-DROID | droid_s31 | close | 0.39 | 0 | inf | 0.44 | 1 | 0.010 | 0.012 |
| pi0.5-DROID | droid_s35 | close | 0.45 | 0 | inf | 0.14 | 0 | 0.006 | 0.031 |
| pi0.5-DROID | droid_s37 | open | 0.41 | 0 | 9 | 0.95 | 9 | 0.018 | 0.023 |
| pi0.5-DROID | droid_s40 | close | 0.61 | 0 | 8 | 0.84 | 6 | 0.012 | 0.017 |
| pi0.5-DROID | droid_s44 | close | 0.55 | 0 | 7 | 0.93 | 6 | 0.029 | 0.062 |
| pi0.5-DROID | droid_s66 | open | 0.30 | 2 | 6 | 1.00 | 4 | 0.111 | 0.061 |
| pi0.5-DROID | droid_s82 | open | 0.22 | 0 | 8 | 0.88 | 8 | 0.013 | 0.006 |
| pi0.5-DROID | droid_s95 | open | 0.69 | 0 | 6 | 0.90 | 6 | 0.014 | 0.013 |
| pi0.5-DROID | droid_s114 | close | 0.20 | 0 | inf | 0.18 | 4 | 0.022 | 0.038 |
| pi0.5-DROID | droid_s119 | open | 0.67 | 0 | 4 | 1.00 | 4 | 0.029 | 0.021 |
| pi0.5-DROID | droid_s137 | open | 0.20 | 2 | 9 | 1.00 | 7 | 0.143 | 0.078 |
| pi0.5-DROID | droid_s155 | close | 0.50 | 1 | 7 | 1.00 | 6 | 0.010 | 0.033 |
| pi0.5-DROID | droid_s167 | open | 0.34 | 0 | 6 | 1.00 | 5 | 0.047 | 0.024 |
