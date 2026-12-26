# `template_transfer` (closed loop): closed-loop steered rollouts

- Task: `KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet` ("close the top drawer of the cabinet"); same task as the templates: False
- alpha=0.25, re-plan every 10 steps, steering for t in [0, 300), episodes [100, 101, 102]
- GIFs: `ep<seed>_<direction>_<arms>.gif`, panels left to right in the arm order.

## Success rate

| Arm | Direction | Success |
|---|---|---:|
| baseline | none | 0% (0/3) |
| direct | +y | 0% (0/3) |
| direct | -y | 0% (0/3) |
| naive | +y | 0% (0/3) |
| naive | -y | 0% (0/3) |
| transfer | +y | 0% (0/3) |
| transfer | -y | 0% (0/3) |

## Motion along the asked axis (mean over episodes)

late/early ~1: keeps drifting; ~0: stops at an offset. chunk CV high or pause share high: stop-and-go. Baseline rows project pi0's own motion on the same axis for reference.

| Direction | Arm | total cm | early cm/step | late cm/step | late/early | chunk CV | pause share |
|---|---|---:|---:|---:|---:|---:|---:|
| +y | baseline | -16.8 | -0.118 | -0.008 | 0.08 | 1.74 | n/a |
| +y | direct | 61.2 | 0.089 | 0.415 | 5.20 | 1.35 | 28% |
| +y | naive | 45.4 | 0.106 | 0.136 | 1.86 | 14.98 | 29% |
| +y | transfer | 28.2 | 0.152 | -0.262 | -1.42 | 11.01 | 27% |
| -y | baseline | 16.8 | 0.118 | 0.008 | 0.08 | 1.74 | 40% |
| -y | direct | 20.6 | 0.216 | -0.004 | -0.01 | 2.88 | 39% |
| -y | naive | 19.4 | 0.192 | 0.002 | 0.01 | 2.47 | 34% |
| -y | transfer | 25.8 | 0.256 | 0.002 | 0.01 | 2.09 | 43% |

## Within-chunk speed profile along the axis (cm/step at chunk step 0..K-1)

| Direction | Arm | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| +y | baseline | -0.050 | -0.070 | -0.073 | -0.073 | -0.066 | -0.062 | -0.054 | -0.052 | -0.038 | -0.022 |
| +y | direct | 0.256 | 0.277 | 0.241 | 0.215 | 0.207 | 0.214 | 0.159 | 0.116 | 0.141 | 0.214 |
| +y | naive | 0.178 | 0.170 | 0.166 | 0.140 | 0.133 | 0.155 | 0.158 | 0.146 | 0.140 | 0.128 |
| +y | transfer | 0.117 | 0.231 | 0.216 | 0.136 | 0.117 | 0.082 | 0.057 | 0.011 | -0.009 | -0.017 |
| -y | baseline | 0.050 | 0.070 | 0.073 | 0.073 | 0.066 | 0.062 | 0.054 | 0.052 | 0.038 | 0.022 |
| -y | direct | 0.087 | 0.129 | 0.116 | 0.093 | 0.071 | 0.052 | 0.046 | 0.036 | 0.032 | 0.026 |
| -y | naive | 0.046 | 0.040 | 0.052 | 0.064 | 0.073 | 0.075 | 0.076 | 0.077 | 0.073 | 0.070 |
| -y | transfer | 0.096 | 0.103 | 0.094 | 0.088 | 0.082 | 0.080 | 0.078 | 0.079 | 0.080 | 0.080 |
