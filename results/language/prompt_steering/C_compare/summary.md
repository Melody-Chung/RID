# `prompt_steering` C: which change gets the demonstrated correction out of pi0?

Chunks: 191 (from runs/language/prompt_steering/B_direct,runs/language/prompt_steering/B_direct3,runs/language/prompt_steering/B_inv); median correction 3.83 cm over the executed steps. Max |base re-decode - saved base| 0 (determinism check).

retention: 1 = the full correction, 0 = pi0 alone. err: distance to the corrected displacement (cm). Typicality: invert the chunk under the ORIGINAL condition (task prompt + observation); N(0,I) gives 1.0. action block = rows 0-9, dims 0-6.

| method | chunks | retention | err cm | gripper ok | action block z^2/n | z^2/n | chi z |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 191 | 0.00 | 3.83 | 92% | 0.62 | 0.999 | -0.0 |
| direct | 191 | 1.00 | 0.00 | 100% | 3.37 | 1.578 | +16.3 |
| prompt:subtask | 191 | -0.01 | 3.85 | 94% | 0.74 | 1.044 | +1.2 |
| prompt:seen_phrase | 191 | 0.01 | 3.78 | 91% | 0.66 | 0.994 | -0.2 |
| prompt:dir_words | 174 | 0.00 | 3.98 | 91% | 0.68 | 1.026 | +0.7 |
| prompt:cfg_w3 | 174 | -0.01 | 4.39 | 90% | 0.98 | 1.649 | +18.4 |
| flow:guided_l0.3_until0 | 191 | 0.75 | 1.12 | 100% | 2.53 | 1.465 | +13.1 |
| flow:guided_l1_until0.5 | 191 | 0.50 | 2.18 | 100% | 1.72 | 1.412 | +11.6 |
| flow:guided_l1_until0.3 | 191 | 1.15 | 1.05 | 100% | 3.82 | 1.838 | +23.7 |
| flow:sdedit_t0.3 | 191 | 0.42 | 2.39 | 99% | 1.47 | 1.301 | +8.5 |
| flow:sdedit_t0.6 | 191 | 0.12 | 3.36 | 96% | 0.76 | 1.037 | +1.0 |
| noise:direction_template | 191 | 1.20 | 1.71 | 100% | 4.53 | 2.133 | +32.0 |
| noise:zstar+0.3eps | 191 | 1.01 | 0.20 | 100% | 3.58 | 1.698 | +19.8 |
| noise:zstar_radial | 191 | 0.66 | 1.31 | 98% | 2.02 | 1.506 | +14.3 |
| noise:z0+(zstar-zc) | 191 | 1.01 | 0.19 | 99% | 3.65 | 1.965 | +27.3 |
| noise:zstar_clip2.5 | 191 | 0.51 | 1.93 | 99% | 1.64 | 1.320 | +9.0 |
| select:best_of_16 | 191 | 0.12 | 3.41 | 93% | 0.65 | 0.998 | -0.1 |
| select:best_of_64 | 191 | 0.17 | 3.21 | 95% | 0.67 | 1.008 | +0.2 |
| select:best_of_256 | 191 | 0.20 | 3.14 | 95% | 0.69 | 1.020 | +0.6 |
| select:most_typical_r0.8 | 191 | 0.82 | 0.76 | 100% | 2.76 | 1.442 | +12.5 |
| select:closest_base_r0.8 | 191 | 0.84 | 0.72 | 100% | 2.88 | 1.444 | +12.6 |
| select:most_typical_r0.5 | 191 | 0.53 | 1.88 | 100% | 1.75 | 1.224 | +6.3 |
| select:closest_base_r0.5 | 191 | 0.55 | 1.77 | 100% | 1.81 | 1.212 | +6.0 |

## By correction size (retention / action block z^2/n)

| method | <2 cm (n=38) | 2-4 cm (n=79) | >4 cm (n=74) |
|---|---:|---:|---:|
| direct | 1.00 / 1.20 | 1.00 / 2.77 | 1.00 / 5.14 |
| select:best_of_16 | 0.25 / 0.61 | 0.13 / 0.67 | 0.09 / 0.66 |
| select:best_of_256 | 0.41 / 0.66 | 0.23 / 0.69 | 0.18 / 0.70 |
| select:most_typical_r0.8 | 0.87 / 0.93 | 0.82 / 2.19 | 0.82 / 3.93 |
| select:closest_base_r0.8 | 0.88 / 0.84 | 0.84 / 2.25 | 0.84 / 4.10 |
| select:most_typical_r0.5 | 0.60 / 0.71 | 0.53 / 1.42 | 0.52 / 2.42 |
| flow:guided_l0.3_until0 | 0.67 / 0.97 | 0.74 / 2.04 | 0.77 / 3.53 |
| flow:sdedit_t0.3 | 0.28 / 0.79 | 0.40 / 1.32 | 0.45 / 2.26 |
| noise:zstar_radial | 0.82 / 0.97 | 0.71 / 1.87 | 0.60 / 3.04 |
| noise:zstar_clip2.5 | 0.89 / 1.00 | 0.63 / 1.70 | 0.35 / 1.97 |

Selection 2 candidates: z = s z* + sqrt(1-s^2) eps, s in 1.0..0.5, 8 each. A candidate with retention >= 0.8 was found in 100% of chunks (>= 0.5: 100%); median chosen s (most typical, r>=0.8) 0.90.

## Inverting the corrected chunk a* under different conditions

Is there a prompt under which Astra's chunk needs only ordinary noise?

| condition | chunks | action block z^2/n | z^2/n | chi z |
|---|---:|---:|---:|---:|
| task | 191 | 3.37 | 1.578 | +16.3 |
| subtask | 191 | 3.47 | 1.581 | +16.4 |
| seen_phrase | 191 | 3.23 | 1.560 | +15.8 |
| dir_words | 174 | 4.12 | 1.629 | +17.8 |
