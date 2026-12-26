# `flow_inversion` 1a: action -> noise -> action

- Probe: `runs/noise_action_map/flow_inversion/1a_probe/probe.npz`
- Task: `open_the_middle_drawer_of_the_cabinet`
- 50 states, 13 episodes; H=50, executed steps=10
- MSE and difference rate compare the decoded chunk with the prompt action, 7 env dims.
- `none` inverts the policy's own chunk (inversion error floor); `edited` inverts the direction-edited prompt actions.

| Method | Subset | n | MSE (chunk) | MSE (executed) | Diff. rate (chunk) | Diff. rate (executed) | ms/inversion | Hit | Rel. to direct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FRS (reverse Euler) | none (A_base) | 50 | 2.568e-04 | 1.822e-04 | 3.77% | 3.08% | 201.4 | n/a | n/a |
| FRS (reverse Euler) | edited (A_ref) | 600 | 2.443e-03 | 2.835e-03 | 10.64% | 11.34% | 201.4 | 100.0% | 0.656 |
| FlowDAgger (reverse Euler + per-step FP) | none (A_base) | 50 | 2.421e-05 | 2.874e-05 | 1.18% | 1.25% | 444.0 | n/a | n/a |
| FlowDAgger (reverse Euler + per-step FP) | edited (A_ref) | 600 | 2.863e-05 | 2.878e-05 | 1.13% | 1.18% | 444.0 | 100.0% | 0.999 |
| UniSteer (per-step fixed point) | none (A_base) | 50 | 1.585e-05 | 2.851e-05 | 0.95% | 1.22% | 883.5 | n/a | n/a |
| UniSteer (per-step fixed point) | edited (A_ref) | 600 | 1.660e-05 | 2.779e-05 | 0.91% | 1.12% | 883.5 | 100.0% | 1.000 |

Direct execution of the prompt action: hit rate 100.0%.

## Error by action group (edited prompt actions, MSE)

| Method | xyz | rotation | gripper |
|---|---:|---:|---:|
| FRS (reverse Euler) | 5.460e-03 | 2.254e-04 | 4.517e-05 |
| FlowDAgger (reverse Euler + per-step FP) | 1.898e-05 | 1.375e-05 | 1.022e-04 |
| UniSteer (per-step fixed point) | 7.308e-06 | 1.083e-05 | 6.181e-05 |

95% intervals (whole-episode bootstrap) are in `action_roundtrip.json`.
Lower MSE / difference rate = more faithful inversion; hit rate and relative-to-direct show whether the decoded chunk keeps the requested motion.
