# `vlm_planner`: planner=codex steer=noise model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | mapper offset ratio (median, IQR) | sign ok |
|---:|---|---:|---:|---:|---|---:|
| 46 | pick up the alphabet soup and put it in the basket | 1/3 | 320 | 89 | 1.03 (0.84-1.37), n=291 | 97% |
| 0 | close the top drawer of the cabinet | 3/3 | 264 | 61 | 1.03 (0.86-1.25), n=189 | 98% |

Mapper offset ratio = (mean action offset the decoded chunk carries) / (offset the mapper was asked for), per commanded axis and segment, in env-action units. 1.0 = the untrained mapper is exact; the `direct` arm is 1.0 by construction (except clipping).
