# `flow_inversion` 1a: action -> noise -> action

- Probe: `runs/noise_action_map/direction_templates/elements/probe/probe.npz`
- Task: `open_the_middle_drawer_of_the_cabinet`
- 50 states, 13 episodes; H=50, executed steps=10
- MSE and difference rate compare the decoded chunk with the prompt action, 7 env dims.
- `none` inverts the policy's own chunk (inversion error floor); `edited` inverts the direction-edited prompt actions.

| Method | Subset | n | MSE (chunk) | MSE (executed) | Diff. rate (chunk) | Diff. rate (executed) | ms/inversion | Hit | Rel. to direct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FlowDAgger (reverse Euler + per-step FP) | none (A_base) | 50 | 2.421e-05 | 2.874e-05 | 1.18% | 1.25% | 368.7 | n/a | n/a |
| FlowDAgger (reverse Euler + per-step FP) | edited (A_ref) | 1400 | 2.348e-05 | 2.719e-05 | 1.06% | 1.15% | 368.7 | 100.0% | 0.999 |

Direct execution of the prompt action: hit rate 100.0%.

## Error by action group (edited prompt actions, MSE)

| Method | xyz | rotation | gripper |
|---|---:|---:|---:|
| FlowDAgger (reverse Euler + per-step FP) | 1.102e-05 | 1.434e-05 | 8.826e-05 |

95% intervals (whole-episode bootstrap) are in `action_roundtrip.json`.
Lower MSE / difference rate = more faithful inversion; hit rate and relative-to-direct show whether the decoded chunk keeps the requested motion.
