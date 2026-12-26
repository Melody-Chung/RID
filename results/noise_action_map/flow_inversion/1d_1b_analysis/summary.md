# `flow_inversion` 1b: noise -> action -> noise

- Probe: `runs/noise_action_map/flow_inversion/1d_probe/probe.npz`
- Task: `KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet`; 50 states
- z ~ N(0, I) -> A = denoise(z) -> z' = invert(A); the full internal chunk is inverted (no padding edits). An unrelated N(0, I) sample would give noise MSE = 2.

| Method | n | Noise MSE | Noise MSE (dims 0-6) | Noise MSE (pad dims) | cos(z, z') | Action MSE after re-decode | ms/inversion |
|---|---:|---:|---:|---:|---:|---:|---:|
| FRS (reverse Euler) | 50 | 2.537e+00 [2.411e+00, 2.693e+00] | 1.171e+00 | 2.919e+00 | -0.2558 | 1.440e-03 | 214.1 |
| FlowDAgger (reverse Euler + per-step FP) | 50 | 2.666e+00 [2.533e+00, 2.829e+00] | 1.120e+00 | 3.098e+00 | -0.2243 | 4.669e-04 | 425.4 |
| UniSteer (per-step fixed point) | 50 | 1.278e+00 [1.225e+00, 1.344e+00] | 1.145e+00 | 1.316e+00 | 0.0198 | 1.756e-05 | 829.4 |

Noise MSE near 0 and cosine near 1 mean the inversion recovers the sampled noise, not just some noise that decodes to the same action.
