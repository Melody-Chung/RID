# `vlm_planner`: planner=none steer=none refine=5 adapt=True model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | sign ok | leak median / p90 | grip ok | solve iters / s |
|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|
| 46 | pick up the alphabet soup and put it in the basket | 2/5 | 326 | 163 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0 | close the top drawer of the cabinet | 0/5 | 400 | 200 | n/a | n/a | n/a | n/a | n/a | n/a |

Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes that were not commanded (0 = pi0's own motion untouched there). Grip ok = the gripper action moved toward the asked side (or already was there). `direct` is exact by construction.
