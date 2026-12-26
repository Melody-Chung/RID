# `flow_inversion` 1c: generalization to unseen states (no test-state inversion)

Templates = mean over training states of (z_direction - z_none) from each method's inverted noise; applied as z_test = z_base_test + template on held-out init states.

| Template source | Arm | Alpha | Cases | Direction hit | Projected cm | Rel. to direct |
|---|---|---:|---:|---:|---:|---:|
| FRS (reverse Euler) | baseline | 0.25 | 300 | 0.0% | 0.000 | 0.000 |
| FRS (reverse Euler) | baseline | 0.5 | 300 | 0.0% | 0.000 | 0.000 |
| FRS (reverse Euler) | direct | 0.25 | 300 | 100.0% | 2.858 | 1.000 |
| FRS (reverse Euler) | direct | 0.5 | 300 | 100.0% | 5.681 | 1.000 |
| FRS (reverse Euler) | transfer | 0.25 | 300 | 100.0% | 1.986 | 0.699 |
| FRS (reverse Euler) | transfer | 0.5 | 300 | 100.0% | 4.023 | 0.712 |
| FRS (reverse Euler) | shuffled | 0.25 | 300 | 0.0% | -0.077 | -0.027 |
| FRS (reverse Euler) | shuffled | 0.5 | 300 | 0.0% | -0.149 | -0.026 |
| FRS (reverse Euler) | random | 0.25 | 300 | 15.3% | 0.008 | 0.003 |
| FRS (reverse Euler) | random | 0.5 | 300 | 16.3% | -0.001 | -0.000 |
| FlowDAgger (reverse Euler + per-step FP) | baseline | 0.25 | 300 | 0.0% | 0.000 | 0.000 |
| FlowDAgger (reverse Euler + per-step FP) | baseline | 0.5 | 300 | 0.0% | 0.000 | 0.000 |
| FlowDAgger (reverse Euler + per-step FP) | direct | 0.25 | 300 | 100.0% | 2.858 | 1.000 |
| FlowDAgger (reverse Euler + per-step FP) | direct | 0.5 | 300 | 100.0% | 5.681 | 1.000 |
| FlowDAgger (reverse Euler + per-step FP) | transfer | 0.25 | 300 | 100.0% | 3.090 | 1.081 |
| FlowDAgger (reverse Euler + per-step FP) | transfer | 0.5 | 300 | 100.0% | 6.232 | 1.096 |
| FlowDAgger (reverse Euler + per-step FP) | shuffled | 0.25 | 300 | 0.0% | -0.185 | -0.063 |
| FlowDAgger (reverse Euler + per-step FP) | shuffled | 0.5 | 300 | 0.0% | -0.343 | -0.059 |
| FlowDAgger (reverse Euler + per-step FP) | random | 0.25 | 300 | 15.7% | 0.010 | 0.003 |
| FlowDAgger (reverse Euler + per-step FP) | random | 0.5 | 300 | 16.0% | -0.002 | -0.000 |
| UniSteer (per-step fixed point) | baseline | 0.25 | 300 | 0.0% | 0.000 | 0.000 |
| UniSteer (per-step fixed point) | baseline | 0.5 | 300 | 0.0% | 0.000 | 0.000 |
| UniSteer (per-step fixed point) | direct | 0.25 | 300 | 100.0% | 2.858 | 1.000 |
| UniSteer (per-step fixed point) | direct | 0.5 | 300 | 100.0% | 5.681 | 1.000 |
| UniSteer (per-step fixed point) | transfer | 0.25 | 300 | 100.0% | 3.110 | 1.087 |
| UniSteer (per-step fixed point) | transfer | 0.5 | 300 | 100.0% | 6.262 | 1.102 |
| UniSteer (per-step fixed point) | shuffled | 0.25 | 300 | 0.0% | -0.185 | -0.064 |
| UniSteer (per-step fixed point) | shuffled | 0.5 | 300 | 0.0% | -0.347 | -0.060 |
| UniSteer (per-step fixed point) | random | 0.25 | 300 | 15.0% | 0.011 | 0.004 |
| UniSteer (per-step fixed point) | random | 0.5 | 300 | 16.7% | -0.002 | -0.000 |

`transfer` should beat `shuffled` and `random` for a method's templates to generalize; `direct` executes the prompt action itself.
