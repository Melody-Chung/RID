# `vlm_planner` qualitative LLM steering: steer=direct planner=codex model=gpt-6.1-sol/medium

Task 58: pick up the ketchup and put it in the tray

| seed | success | steps | LLM calls | GIF |
|---:|---:|---:|---:|---|
| 100 | False | 400 | 26 | libero_90_58/ep100_fail.gif |
| 101 | True | 352 | 22 | libero_90_58/ep101_ok.gif |
| 102 | True | 224 | 16 | libero_90_58/ep102_ok.gif |

Success 2/3, mean LLM calls 21.3
