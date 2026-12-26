# `vlm_planner` qualitative LLM steering: steer=direct planner=codex model=gpt-6.1-sol/low

Task 58: pick up the ketchup and put it in the tray

| seed | success | steps | LLM calls | GIF |
|---:|---:|---:|---:|---|
| 100 | False | 400 | 23 | libero_90_58/ep100_fail.gif |
| 101 | False | 400 | 19 | libero_90_58/ep101_fail.gif |
| 102 | True | 176 | 14 | libero_90_58/ep102_ok.gif |

Success 1/3, mean LLM calls 18.7
