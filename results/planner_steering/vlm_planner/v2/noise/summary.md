# `vlm_planner`: planner=codex steer=noise refine=5 adapt=True model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | sign ok | leak median / p90 | grip ok | solve iters / s |
|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|
| 46 | pick up the alphabet soup and put it in the basket | 2/5 | 300 | 106 | 0.99 (0.93-1.05), n=326 | 84% | 100% | 0.011 / 0.024 | 100% (n=58) | 3.2 / 0.78 |
| 0 | close the top drawer of the cabinet | 3/5 | 267 | 107 | 1.00 (0.93-1.06), n=314 | 86% | 99% | 0.010 / 0.026 | 100% (n=80) | 3.6 / 0.84 |

Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes that were not commanded (0 = pi0's own motion untouched there). Grip ok = the gripper action moved toward the asked side (or already was there). `direct` is exact by construction.
