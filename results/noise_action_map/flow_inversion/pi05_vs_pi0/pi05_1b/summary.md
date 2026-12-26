# `flow_inversion` 1b: noise -> action -> noise

- Probe: `runs/noise_action_map/direction_templates/elements_pi05/probe/probe.npz`
- Task: `open_the_middle_drawer_of_the_cabinet`; 50 states
- z ~ N(0, I) -> A = denoise(z) -> z' = invert(A); the full internal chunk is inverted (no padding edits). An unrelated N(0, I) sample would give noise MSE = 2.

| Method | n | Noise MSE | Noise MSE (dims 0-6) | Noise MSE (pad dims) | cos(z, z') | Action MSE after re-decode | ms/inversion |
|---|---:|---:|---:|---:|---:|---:|---:|
| FlowDAgger (reverse Euler + per-step FP) | 50 | 2.274e+00 [2.121e+00, 2.436e+00] | 1.180e+00 | 2.581e+00 | -0.2714 | 6.803e-06 | 479.2 |

Noise MSE near 0 and cosine near 1 mean the inversion recovers the sampled noise, not just some noise that decodes to the same action.
