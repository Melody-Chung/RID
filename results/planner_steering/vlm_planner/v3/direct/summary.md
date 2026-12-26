# `vlm_planner`: planner=codex steer=direct refine=5 solve=rows grip_latch=True adapt=True model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | sign ok | leak median / p90 | row error median / p90 | grip ok | solve iters / s |
|---:|---|---:|---:|---:|---|---:|---:|---|---|---:|---|
| 46 | pick up the alphabet soup and put it in the basket | 5/5 | 103 | 49 | 1.00 (1.00-1.00), n=138 | 85% | 100% | 0.000 / 0.000 | nan / nan | 78% (n=9) | 0.0 / 0.00 |

Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes that were not commanded (0 = pi0's own motion untouched there). Row error = RMS over executed rows and axes of (row offset - request): swerving inside a segment. Grip ok = the gripper action moved toward the asked side (or already was there). `direct` is exact by construction.
