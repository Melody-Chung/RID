# `vlm_planner`: planner=codex steer=noise refine=5 solve=rows grip_latch=True adapt=True model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | sign ok | leak median / p90 | row error median / p90 | grip ok | solve iters / s |
|---:|---|---:|---:|---:|---|---:|---:|---|---|---:|---|
| 46 | pick up the alphabet soup and put it in the basket | 5/5 | 103 | 48 | 0.97 (0.90-1.02), n=138 | 87% | 100% | 0.008 / 0.021 | 0.022 / 0.051 | 100% (n=10) | 3.6 / 0.83 |

Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes that were not commanded (0 = pi0's own motion untouched there). Row error = RMS over executed rows and axes of (row offset - request): swerving inside a segment. Grip ok = the gripper action moved toward the asked side (or already was there). `direct` is exact by construction.
