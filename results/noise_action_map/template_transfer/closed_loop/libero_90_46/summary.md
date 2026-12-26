# `template_transfer` (closed loop): closed-loop steered rollouts

- Task: `LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket` ("pick up the alphabet soup and put it in the basket"); same task as the templates: False
- alpha=0.25, re-plan every 10 steps, steering for t in [0, 300), episodes [100, 101, 102]
- GIFs: `ep<seed>_<direction>_<arms>.gif`, panels left to right in the arm order.

## Success rate

| Arm | Direction | Success |
|---|---|---:|
| baseline | none | 33% (1/3) |
| direct | +y | 0% (0/3) |
| direct | -y | 0% (0/3) |
| naive | +y | 0% (0/3) |
| naive | -y | 0% (0/3) |
| transfer | +y | 33% (1/3) |
| transfer | -y | 0% (0/3) |

## Motion along the asked axis (mean over episodes)

late/early ~1: keeps drifting; ~0: stops at an offset. chunk CV high or pause share high: stop-and-go. Baseline rows project pi0's own motion on the same axis for reference.

| Direction | Arm | total cm | early cm/step | late cm/step | late/early | chunk CV | pause share |
|---|---|---:|---:|---:|---:|---:|---:|
| +y | baseline | 1.7 | -0.165 | 0.215 | -1.32 | 6.19 | 44% |
| +y | direct | -6.5 | -0.070 | 0.001 | 0.01 | 5.74 | 44% |
| +y | naive | 17.2 | -0.107 | 0.243 | -1.93 | 3.99 | 43% |
| +y | transfer | 3.8 | -0.105 | 0.218 | -1.19 | 4.42 | 43% |
| -y | baseline | -1.7 | 0.165 | -0.215 | -1.32 | 6.19 | 25% |
| -y | direct | 70.6 | 0.346 | 0.159 | 0.37 | 1.59 | 17% |
| -y | naive | 52.9 | 0.273 | 0.143 | 0.54 | 1.25 | 17% |
| -y | transfer | 62.7 | 0.264 | 0.182 | 0.69 | 1.07 | 17% |

## Within-chunk speed profile along the axis (cm/step at chunk step 0..K-1)

| Direction | Arm | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| +y | baseline | 0.005 | 0.008 | 0.011 | 0.009 | 0.008 | 0.008 | 0.006 | 0.008 | 0.012 | 0.015 |
| +y | direct | -0.023 | -0.030 | -0.031 | -0.030 | -0.027 | -0.024 | -0.023 | -0.019 | -0.010 | 0.002 |
| +y | naive | 0.062 | 0.023 | 0.022 | 0.028 | 0.036 | 0.047 | 0.061 | 0.075 | 0.098 | 0.120 |
| +y | transfer | 0.053 | 0.065 | 0.049 | 0.031 | 0.014 | 0.007 | 0.008 | 0.012 | 0.019 | 0.030 |
| -y | baseline | -0.005 | -0.008 | -0.011 | -0.009 | -0.008 | -0.008 | -0.006 | -0.008 | -0.012 | -0.015 |
| -y | direct | 0.223 | 0.280 | 0.281 | 0.278 | 0.268 | 0.241 | 0.214 | 0.208 | 0.190 | 0.169 |
| -y | naive | 0.167 | 0.151 | 0.158 | 0.168 | 0.173 | 0.178 | 0.184 | 0.191 | 0.195 | 0.198 |
| -y | transfer | 0.222 | 0.256 | 0.238 | 0.220 | 0.206 | 0.196 | 0.190 | 0.189 | 0.188 | 0.185 |
