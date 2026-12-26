# `flow_inversion` 1a: action -> noise -> action

- Probe: `runs/noise_action_map/flow_inversion/1d_probe/probe.npz`
- Task: `KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet`
- 50 states, 13 episodes; H=50, executed steps=10
- MSE and difference rate compare the decoded chunk with the prompt action, 7 env dims.
- `none` inverts the policy's own chunk (inversion error floor); `edited` inverts the direction-edited prompt actions.

| Method | Subset | n | MSE (chunk) | MSE (executed) | Diff. rate (chunk) | Diff. rate (executed) | ms/inversion | Hit | Rel. to direct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FRS (reverse Euler) | none (A_base) | 50 | 2.356e-03 | 3.111e-04 | 6.79% | 3.92% | 172.9 | n/a | n/a |
| FRS (reverse Euler) | edited (A_ref) | 600 | 4.483e-03 | 2.897e-03 | 13.10% | 11.43% | 172.9 | 97.3% | 0.667 |
| FlowDAgger (reverse Euler + per-step FP) | none (A_base) | 50 | 4.873e-04 | 2.507e-05 | 1.93% | 1.16% | 381.3 | n/a | n/a |
| FlowDAgger (reverse Euler + per-step FP) | edited (A_ref) | 600 | 3.207e-04 | 2.504e-05 | 1.64% | 1.10% | 381.3 | 97.5% | 0.999 |
| UniSteer (per-step fixed point) | none (A_base) | 50 | 1.729e-05 | 2.068e-05 | 0.96% | 1.04% | 796.7 | n/a | n/a |
| UniSteer (per-step fixed point) | edited (A_ref) | 600 | 8.973e-05 | 2.068e-05 | 1.05% | 0.96% | 796.7 | 97.5% | 1.000 |

Direct execution of the prompt action: hit rate 97.3%.

## Error by action group (edited prompt actions, MSE)

| Method | xyz | rotation | gripper |
|---|---:|---:|---:|
| FRS (reverse Euler) | 6.200e-03 | 2.052e-04 | 1.216e-02 |
| FlowDAgger (reverse Euler + per-step FP) | 1.515e-05 | 1.376e-05 | 2.158e-03 |
| UniSteer (per-step fixed point) | 8.116e-06 | 9.676e-06 | 5.747e-04 |

95% intervals (whole-episode bootstrap) are in `action_roundtrip.json`.
Lower MSE / difference rate = more faithful inversion; hit rate and relative-to-direct show whether the decoded chunk keeps the requested motion.
