# `flow_inversion` 1a: action -> noise -> action

- Probe: `runs/noise_action_map/direction_templates/elements_pi05/probe/probe.npz`
- Task: `open_the_middle_drawer_of_the_cabinet`
- 50 states, 13 episodes; H=10, executed steps=10
- MSE and difference rate compare the decoded chunk with the prompt action, 7 env dims.
- `none` inverts the policy's own chunk (inversion error floor); `edited` inverts the direction-edited prompt actions.

| Method | Subset | n | MSE (chunk) | MSE (executed) | Diff. rate (chunk) | Diff. rate (executed) | ms/inversion | Hit | Rel. to direct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FlowDAgger (reverse Euler + per-step FP) | none (A_base) | 50 | 9.848e-06 | 9.848e-06 | 0.74% | 0.74% | 367.0 | n/a | n/a |
| FlowDAgger (reverse Euler + per-step FP) | edited (A_ref) | 1400 | 1.611e-05 | 1.611e-05 | 0.83% | 0.83% | 367.0 | 100.0% | 0.994 |

Direct execution of the prompt action: hit rate 100.0%.

## Error by action group (edited prompt actions, MSE)

| Method | xyz | rotation | gripper |
|---|---:|---:|---:|
| FlowDAgger (reverse Euler + per-step FP) | 2.812e-05 | 9.382e-07 | 2.557e-05 |

95% intervals (whole-episode bootstrap) are in `action_roundtrip.json`.
Lower MSE / difference rate = more faithful inversion; hit rate and relative-to-direct show whether the decoded chunk keeps the requested motion.
