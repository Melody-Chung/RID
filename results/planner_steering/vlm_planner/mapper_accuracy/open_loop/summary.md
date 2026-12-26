# `vlm_planner`: planner=scripted steer=noise refine=0 adapt=False model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | sign ok | leak median / p90 | grip ok | solve iters / s |
|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|
| 46 | pick up the alphabet soup and put it in the basket | 1/2 | 189 | 47 | 0.75 (0.58-1.13), n=57 | 21% | 100% | 0.009 / 0.044 | 62% (n=8) | 0.0 / 0.17 |
| 0 | close the top drawer of the cabinet | 0/2 | 200 | 51 | 1.43 (1.04-1.93), n=58 | 26% | 98% | 0.024 / 0.125 | 90% (n=10) | 0.0 / 0.17 |

Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes that were not commanded (0 = pi0's own motion untouched there). Grip ok = the gripper action moved toward the asked side (or already was there). `direct` is exact by construction.
