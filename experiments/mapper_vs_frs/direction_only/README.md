# One direction per episode, without distance or controller

**In short.** Too little information for any route: the best arm (noise centre at a quarter of the strength) lifts the named object in 17 of 90 episodes, the best residual in 11, and RL does not learn.

## Run

```bash
bash experiments/mapper_vs_frs/direction_only/run.sh
```

## Question

In [retarget_rl](../retarget_rl) the controller knows the target position. What is left if the planner gives one direction per episode and nothing else? ([DESIGN.md](DESIGN.md))

## Design

- libero_90 task 46, three target objects, 90 evaluation episodes per arm. The push is s × direction on every chunk; the RL actors see no positions and get a reward only for a lift.

## Results

| Arm | s | Named object lifted (n = 90) |
|---|---:|---:|
| pi0 alone | – | 6 |
| noise centre | 0.25 | **17** |
| noise centre | 0.5 / 1 | 1 / 0 |
| residual | 0.25 | 11 |
| residual | 0.5 / 1 | 4 / 0 |
| noise centre + DSRL | 0.5 | 2 |
| residual + RL | 0.5 | 7 |

- Best noise arm against best residual: 10 / 4 discordant episodes, p = 0.18. All arms are close to the floor.
- Both RL curves stay flat over 800 episodes (at most 0.07).

<p><img src="../../../results/mapper_vs_frs/direction_only/fig_direction.png" width="90%" alt="Named object lifted with one direction per episode"></p>

Files: [summary.md](../../../results/mapper_vs_frs/direction_only/summary.md)
