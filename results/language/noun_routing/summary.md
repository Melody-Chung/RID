# `noun_routing`: where is the object noun lost between the prompt and the action?

Open loop on 80 simulator states (libero_90 58 and 46, seeds 100–109, 4 stages of a scripted descent), every object noun in the task's own sentence, 16 shared noises. Chance for an object choice = 0.22.

## Checks

| model | states | determinism | vs backend denoise | full-prefix patch = prompt B |
|---|---:|---:|---:|---:|
| pi0-LIBERO | 80 | 0.0 | 0.0 | 0.0 |
| pi0.5-LIBERO | 80 | 0.0 | 0.0 | 0.0 |

## 1. Behaviour: does the aim follow the noun?

follow = share of noises aiming at the named object; noun effect = follow minus the share aiming at that object when another noun is named (0 = the noun does nothing). Prompt / noise effect = median distance between internal actions (rows 0–9, 7 dims) for two prompts with the same noise / two noises with the same prompt; floor = the same prompt decoded with a batch-1 prefix (bf16 numerics).

| model | subset | states | follow | noun effect | prompt effect | noise effect | numerical floor | floor: aim changes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pi0-LIBERO | all | 80 | 0.25 | 0.03 | 2.183 | 1.356 | 0.026 | 0.00 |
| pi0-LIBERO | init | 20 | 0.21 | -0.02 | 1.531 | 1.409 | 0.019 | 0.00 |
| pi0-LIBERO | hover_hi | 20 | 0.24 | 0.02 | 3.229 | 1.145 | 0.029 | 0.01 |
| pi0-LIBERO | hover_lo | 20 | 0.28 | 0.07 | 2.417 | 1.383 | 0.031 | 0.00 |
| pi0-LIBERO | low | 20 | 0.26 | 0.04 | 1.797 | 1.493 | 0.029 | 0.00 |
| pi0-LIBERO | task 58 | 40 | 0.27 | 0.09 | 2.183 | 1.297 | 0.024 | 0.00 |
| pi0-LIBERO | task 46 | 40 | 0.22 | -0.04 | 2.259 | 1.402 | 0.035 | 0.01 |
| pi0.5-LIBERO | all | 80 | 0.30 | 0.09 | 0.745 | 0.424 | 0.008 | 0.00 |
| pi0.5-LIBERO | init | 20 | 0.20 | -0.03 | 0.528 | 0.372 | 0.007 | 0.00 |
| pi0.5-LIBERO | hover_hi | 20 | 0.34 | 0.14 | 1.422 | 0.361 | 0.007 | 0.00 |
| pi0.5-LIBERO | hover_lo | 20 | 0.32 | 0.12 | 0.619 | 0.473 | 0.008 | 0.00 |
| pi0.5-LIBERO | low | 20 | 0.34 | 0.15 | 1.924 | 1.146 | 0.013 | 0.01 |
| pi0.5-LIBERO | task 58 | 40 | 0.30 | 0.12 | 1.468 | 0.428 | 0.008 | 0.00 |
| pi0.5-LIBERO | task 46 | 40 | 0.30 | 0.07 | 0.534 | 0.422 | 0.007 | 0.00 |

## 2. Attention of the action tokens (mean over layers)

Share of the action queries' attention (heads, denoising steps, noises averaged); the rest goes to the action expert's own tokens. Per token = share / number of tokens in the group.

| model | base image | wrist image | BOS | noun | other prompt words | rest of text | own tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| pi0-LIBERO share | 0.222 | 0.312 | 0.118 | 0.003 | 0.010 | 0.004 | 0.331 |
| pi0-LIBERO per token (×1000) | 0.87 | 1.22 | 118.33 | 1.97 | 1.12 | 3.68 | |
| pi0-LIBERO tokens | 256.0 | 256.0 | 1.0 | 1.7 | 9.0 | 1.0 | |
| pi0.5-LIBERO share | 0.097 | 0.266 | 0.303 | 0.016 | 0.032 | 0.040 | 0.246 |
| pi0.5-LIBERO per token (×1000) | 0.38 | 1.04 | 303.19 | 9.43 | 3.50 | 39.86 | |
| pi0.5-LIBERO tokens | 256.0 | 256.0 | 1.0 | 1.7 | 9.0 | 1.0 | |

Inside the prefix, image tokens give pi0-LIBERO 37.8 %, pi0.5-LIBERO 47.0 % of their attention to the text (mean over layers).

## 3. Grounding and probe (best layer, mean over layers)

noun → object: within a state, the object whose patches get the largest noun-specific share of the noun tokens' attention (prompt minus the mean over prompts) is the named one. action → object: the same for the action tokens' attention. Probe: leave-one-seed-out nearest-centroid classifier of the noun from state-centred image-token values.

| model | noun → object best (layer) / mean | named / other object attention (ratio of sums), best | action → object best (layer) / mean | probe base best (layer) | probe wrist best (layer) | noun-induced change of base image values (rel., max over layers) |
|---|---:|---:|---:|---:|---:|---:|
| pi0-LIBERO | 0.38 (L6) / 0.23 | 1.23 | 0.28 (L16) / 0.20 | 1.00 (L1) | 1.00 (L1) | 0.3664 |
| pi0.5-LIBERO | 0.69 (L13) / 0.49 | 3.90 | 0.69 (L9) / 0.50 | 1.00 (L1) | 1.00 (L1) | 0.2687 |

## 4. Patching: prompt B's keys/values into prompt A

transfer = Σ⟨a_patch − a_A, a_B − a_A⟩ / Σ|a_B − a_A|² over noises and pairs (target noun ↔ each other noun, both orders); aim follows = share of the noises whose aim differs between A and B where the patched decode aims like B. 'all Lx-y' needs texts with the same token count.

| variant | pi0-LIBERO transfer | aim follows | pairs | pi0.5-LIBERO transfer | aim follows | pairs |
|---|---:|---:|---:|---:|---:|---:|
| full | 1.00 | 1.00 | 560 (3124 noises differ) | 1.00 | 1.00 | 560 (2298 noises differ) |
| text | 0.05 | 0.07 | 560 (3124 noises differ) | 0.09 | 0.10 | 560 (2298 noises differ) |
| image | 0.95 | 0.92 | 560 (3124 noises differ) | 0.91 | 0.87 | 560 (2298 noises differ) |
| img L0-2 | 0.00 | 0.00 | 560 (3124 noises differ) | 0.00 | 0.00 | 560 (2298 noises differ) |
| img L3-5 | 0.01 | 0.01 | 560 (3124 noises differ) | 0.00 | 0.00 | 560 (2298 noises differ) |
| img L6-8 | 0.01 | 0.02 | 560 (3124 noises differ) | 0.02 | 0.01 | 560 (2298 noises differ) |
| img L9-11 | 0.03 | 0.04 | 560 (3124 noises differ) | 0.09 | 0.03 | 560 (2298 noises differ) |
| img L12-14 | 0.17 | 0.13 | 560 (3124 noises differ) | 0.65 | 0.58 | 560 (2298 noises differ) |
| img L15-17 | 0.74 | 0.75 | 560 (3124 noises differ) | 0.16 | 0.16 | 560 (2298 noises differ) |
| all L0-2 | 0.00 | 0.00 | 240 (1430 noises differ) | 0.00 | 0.00 | 240 (1014 noises differ) |
| all L3-5 | 0.00 | 0.01 | 240 (1430 noises differ) | 0.00 | 0.00 | 240 (1014 noises differ) |
| all L6-8 | 0.03 | 0.04 | 240 (1430 noises differ) | 0.02 | 0.01 | 240 (1014 noises differ) |
| all L9-11 | 0.05 | 0.06 | 240 (1430 noises differ) | 0.11 | 0.04 | 240 (1014 noises differ) |
| all L12-14 | 0.16 | 0.12 | 240 (1430 noises differ) | 0.67 | 0.71 | 240 (1014 noises differ) |
| all L15-17 | 0.76 | 0.77 | 240 (1430 noises differ) | 0.21 | 0.16 | 240 (1014 noises differ) |

## 5. Inference-time edits

Attention bias on the prefix keys in every action-expert layer (mute = −30; ×4 / ×16 = +log 4 / +log 16 on the noun tokens); image extrapolation = the image tokens' keys/values moved α times as far from the mean over nouns. action change = median distance from the unedited decode (same units as §1).

| edit | pi0-LIBERO follow | noun effect | action change | pi0.5-LIBERO follow | noun effect | action change |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.25 | 0.03 | 0.000 | 0.30 | 0.09 | 0.000 |
| mute noun | 0.24 | 0.02 | 0.136 | 0.30 | 0.09 | 0.079 |
| noun x4 | 0.25 | 0.03 | 0.127 | 0.30 | 0.09 | 0.111 |
| noun x16 | 0.26 | 0.04 | 0.366 | 0.30 | 0.09 | 0.286 |
| mute text | 0.24 | 0.02 | 0.243 | 0.30 | 0.10 | 0.247 |
| image extrap 2 | 0.27 | 0.05 | 1.234 | 0.39 | 0.21 | 0.479 |
| image extrap 4 | 0.25 | 0.03 | 4.313 | 0.49 | 0.34 | 3.639 |

Figures: `fig_attention.png`, `fig_grounding.png`, `fig_patching.png`, `fig_maps_<model>.png`.
