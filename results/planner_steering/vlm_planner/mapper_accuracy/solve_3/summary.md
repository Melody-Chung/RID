# `vlm_planner`: planner=scripted steer=noise refine=3 adapt=True model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | sign ok | leak median / p90 | grip ok | solve iters / s |
|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|
| 46 | pick up the alphabet soup and put it in the basket | 1/2 | 183 | 46 | 0.98 (0.93-1.07), n=55 | 76% | 96% | 0.008 / 0.021 | 100% (n=8) | 1.9 / 0.48 |
| 0 | close the top drawer of the cabinet | 0/2 | 200 | 51 | 1.00 (0.93-1.21), n=59 | 63% | 98% | 0.012 / 0.042 | 100% (n=10) | 2.0 / 0.49 |

Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes that were not commanded (0 = pi0's own motion untouched there). Grip ok = the gripper action moved toward the asked side (or already was there). `direct` is exact by construction.
