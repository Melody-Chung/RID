# `vlm_planner`: planner=codex steer=direct model=gpt-6-astra/medium

| task | instruction | success | mean steps | planner calls | mapper offset ratio (median, IQR) | sign ok |
|---:|---|---:|---:|---:|---|---:|
| 46 | pick up the alphabet soup and put it in the basket | 3/3 | 100 | 25 | 1.00 (1.00-1.00), n=72 | 100% |
| 0 | close the top drawer of the cabinet | 3/3 | 264 | 59 | 1.00 (1.00-1.00), n=172 | 100% |

Mapper offset ratio = (mean action offset the decoded chunk carries) / (offset the mapper was asked for), per commanded axis and segment, in env-action units. 1.0 = the untrained mapper is exact; the `direct` arm is 1.0 by construction (except clipping).
