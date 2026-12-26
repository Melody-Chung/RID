# Flow inversion: FRS, FlowDAgger, UniSteer

**In short.** FlowDAgger and UniSteer turn an action into noise and back almost without loss; FRS keeps about two thirds of the displacement. None of them recovers the noise the action came from, but the averaged edits transfer to unseen states.

## Run

```bash
bash experiments/noise_action_map/flow_inversion/run_all.sh
bash experiments/noise_action_map/flow_inversion/run_1a_action_roundtrip.sh   # or one part: 1a, 1b, 1c, 1d
```

## Question

Which of FRS, FlowDAgger and UniSteer inverts most faithfully? Can the inverted noise be used on
unseen states?

## Design

- **1a action → noise → action**: 50 states × 6 translation directions (±x, ±y, ±z) × α ∈ {0.25, 0.5} = 600 edits;
  every branch executes 10 steps from the same snapshot. Compares `A_rec` with `A_ref`: MSE, difference rate
  `‖A_rec − A_ref‖/‖A_ref‖`, hit rate, and displacement relative to direct (executing `A_ref` itself). The `none`
  rows invert the policy's own chunk: the error floor.
- **1b noise → action → noise**: `z ~ N(0,I) → A → z′ = invert(A)`; is the original z recovered? An unrelated
  sample gives noise MSE = 2.
- **1c transfer to unseen states**: templates `template = mean(z_dir − z_none)` from the 1a training states are
  added to `z_base` of new states (init 13–25), **with no inversion at test time**. Five arms: baseline, direct,
  transfer, shuffled (direction labels rotated), random (noise with the same norm).
- **1d**: 1a and 1b repeated on the unseen task (libero_90 0).

## Results

1a (seen task, 600 edited cases):

| Method | Diff. rate (executed) | Hit | Displacement / direct | ms per inversion |
|---|---:|---:|---:|---:|
| FRS | 11.3% | 100% | **0.656** | 201 |
| FlowDAgger | 1.18% | 100% | **0.999** | 444 |
| UniSteer | 1.12% | 100% | **1.000** | 884 |

1b:

| Method | Noise MSE | cos(z, z′) | Action MSE after re-decode |
|---|---:|---:|---:|
| FRS | 2.09 | −0.08 | 2.2e-4 |
| FlowDAgger | 2.20 | −0.06 | 5.0e-6 |
| UniSteer | 1.18 | 0.10 | 1.6e-5 |

1c (transfer arm, α = 0.25 / 0.5):

| Template source | Hit | Displacement / direct | Shuffled hit | Random hit |
|---|---:|---:|---:|---:|
| FRS | 100% | 0.70 / 0.71 | 0% | 15–16% |
| FlowDAgger | 100% | 1.08 / 1.10 | 0% | 16% |
| UniSteer | 100% | 1.09 / 1.10 | 0% | 15–17% |

1d (unseen task): same picture as the seen task. FlowDAgger / UniSteer reach 0.999 / 1.000 of direct, FRS 0.667;
hit rate ~97.5% (direct itself 97.3%). 1b again fails to recover the noise (cos −0.26 to 0.02).

## Conclusion

- FlowDAgger and UniSteer invert actions almost losslessly; FRS pulls the action back toward the policy's own
  behavior and keeps only ~2/3 of the displacement. FlowDAgger is about twice as fast as UniSteer, so the later
  experiments use FlowDAgger.
- **Inversion is not unique**: no method recovers the original noise (MSE ≈ an unrelated sample), yet the decoded
  action is right. Inversion returns *some* noise that decodes to the same action.
- Even so, averaged direction templates **transfer** to unseen states, while the shuffled and random controls
  fail: the effect comes from the direction itself.

<p>
<img src="../../../results/noise_action_map/flow_inversion/1a_analysis/action_diff_rate.png" width="49%" alt="flow_inversion 1a difference rate">
<img src="../../../results/noise_action_map/flow_inversion/1b_analysis/noise_mse.png" width="49%" alt="flow_inversion 1b noise MSE">
</p>

*Left: 1a difference rate of the three methods. Right: 1b noise-recovery error.*

<img src="../../../results/noise_action_map/flow_inversion/1c_flowdagger/01_transfer_control.png" width="70%" alt="flow_inversion 1c transfer vs controls">

*1c (FlowDAgger templates): transfer against baseline / direct / shuffled / random.*

Files: [1a](../../../results/noise_action_map/flow_inversion/1a_analysis/summary.md), [1b](../../../results/noise_action_map/flow_inversion/1b_analysis/summary.md), [1c comparison](../../../results/noise_action_map/flow_inversion/1c_analysis/summary.md)
(per method: [FRS](../../../results/noise_action_map/flow_inversion/1c_frs/summary.md), [FlowDAgger](../../../results/noise_action_map/flow_inversion/1c_flowdagger/summary.md), [UniSteer](../../../results/noise_action_map/flow_inversion/1c_unisteer/summary.md)),
[1d-1a](../../../results/noise_action_map/flow_inversion/1d_1a_analysis/summary.md), [1d-1b](../../../results/noise_action_map/flow_inversion/1d_1b_analysis/summary.md)

## pi0.5 against pi0

The same checks on the 14 element directions (`direction_templates` probe) for both models, run before pi0.5 was used in [grasp_words](../../language/grasp_words) (`run.sh` there):

| FlowDAgger inversion | pi0-LIBERO | pi0.5-LIBERO |
|---|---:|---:|
| action error after the round trip (edited chunks) | 1.18 % | 0.74 % |

Reports: [pi0](../../../results/noise_action_map/flow_inversion/pi05_vs_pi0/pi0_1a/summary.md), [pi0.5](../../../results/noise_action_map/flow_inversion/pi05_vs_pi0/pi05_1a/summary.md).
