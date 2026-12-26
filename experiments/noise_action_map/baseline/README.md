# Baseline success of pi0-LIBERO

**In short.** The frozen policy solves the task it was trained on (100 %) and fails the unseen one (0 %), so libero_90 can be used to test steering on unseen tasks.

## Run

```bash
bash experiments/noise_action_map/baseline/run.sh --suite libero_goal --task-ids 0 --episodes 10 --max-t 300
bash experiments/noise_action_map/baseline/run.sh --suite libero_90 --task-ids 0 --episodes 10 --max-t 400
```

## Question

How often does the unmodified pi0 succeed on the seen and unseen task? This picks the tasks for
the later experiments.

## Design

10 episodes per task, 5 executed steps per chunk; max_t 300 (seen) and 400 (unseen).

## Results

| Task | Success |
|---|---:|
| libero_goal 0 "open the middle drawer" (seen) | **100%** |
| libero_90 0 "close the top drawer" (unseen) | **0%** |

## Conclusion

Libero_90 is genuinely unseen for pi0 and can be used to test transfer.

Files: [seen/summary.md](../../../results/noise_action_map/baseline/seen/summary.md), [unseen/summary.md](../../../results/noise_action_map/baseline/unseen/summary.md)
