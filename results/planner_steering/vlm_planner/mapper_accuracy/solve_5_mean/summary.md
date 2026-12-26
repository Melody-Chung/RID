# `vlm_planner`: planner=scripted steer=noise refine=5 solve=mean grip_latch=False adapt=True model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | sign ok | leak median / p90 | row error median / p90 | grip ok | solve iters / s |
|---:|---|---:|---:|---:|---|---:|---:|---|---|---:|---|
| 46 | pick up the alphabet soup and put it in the basket | 1/2 | 174 | 44 | 0.95 (0.87-1.00), n=52 | 94% | 100% | 0.008 / 0.022 | 0.026 / 0.053 | 100% (n=8) | 1.8 / 0.48 |
| 0 | close the top drawer of the cabinet | 0/2 | 200 | 51 | 0.98 (0.92-1.06), n=61 | 87% | 100% | 0.011 / 0.026 | 0.033 / 0.071 | 100% (n=10) | 2.5 / 0.60 |

Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes that were not commanded (0 = pi0's own motion untouched there). Row error = RMS over executed rows and axes of (row offset - request): swerving inside a segment. Grip ok = the gripper action moved toward the asked side (or already was there). `direct` is exact by construction.
