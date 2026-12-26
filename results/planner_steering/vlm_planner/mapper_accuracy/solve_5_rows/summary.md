# `vlm_planner`: planner=scripted steer=noise refine=5 solve=rows grip_latch=False adapt=True model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | sign ok | leak median / p90 | row error median / p90 | grip ok | solve iters / s |
|---:|---|---:|---:|---:|---|---:|---:|---|---|---:|---|
| 46 | pick up the alphabet soup and put it in the basket | 1/2 | 169 | 43 | 0.99 (0.95-1.05), n=50 | 86% | 100% | 0.008 / 0.023 | 0.016 / 0.038 | 100% (n=8) | 3.0 / 0.69 |
| 0 | close the top drawer of the cabinet | 0/2 | 200 | 51 | 0.98 (0.92-1.06), n=63 | 84% | 100% | 0.009 / 0.023 | 0.018 / 0.052 | 100% (n=9) | 3.4 / 0.75 |

Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes that were not commanded (0 = pi0's own motion untouched there). Row error = RMS over executed rows and axes of (row offset - request): swerving inside a segment. Grip ok = the gripper action moved toward the asked side (or already was there). `direct` is exact by construction.
