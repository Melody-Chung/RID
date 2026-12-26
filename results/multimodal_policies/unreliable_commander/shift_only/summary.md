# `unreliable_commander` (shift-only card): Astra gets only the displacement of each setting (D3IL Avoiding)

Policies: flow_s0_k2, flow_s1_k2. 90 paired episodes per arm, level and policy. As `unreliable_commander`, but the map card has no columns on the gap taken, collisions or the goal line. "Full card" = the first part, same episodes. In brackets: each training.

| arm | completed, exact | completed, shifted 8 cm | followed, exact | followed, shifted 8 cm | collided, exact | collided, shifted 8 cm |
|---|---:|---:|---:|---:|---:|---:|
| policy alone (new noise) | 0.94 (0.96 / 0.93) | 0.94 (0.96 / 0.93) | 0.29 (0.30 / 0.28) | 0.29 (0.30 / 0.28) | 0.06 (0.04 / 0.07) | 0.06 (0.04 / 0.07) |
| **Astra → noise** | 0.70 (0.70 / 0.70) | 0.71 (0.71 / 0.71) | 0.54 (0.50 / 0.59) | 0.54 (0.50 / 0.59) | 0.30 (0.30 / 0.30) | 0.29 (0.29 / 0.29) |
| **Astra → residual** | 0.73 (0.79 / 0.67) | 0.73 (0.78 / 0.69) | 0.55 (0.57 / 0.53) | 0.54 (0.57 / 0.52) | 0.27 (0.21 / 0.33) | 0.22 (0.13 / 0.30) |
| Astra → noise, full card | 0.87 (0.89 / 0.86) | 0.86 (0.86 / 0.86) | 0.52 (0.49 / 0.56) | 0.54 (0.49 / 0.59) | 0.13 (0.11 / 0.14) | 0.14 (0.14 / 0.14) |
| Astra → residual, full card | 0.83 (0.79 / 0.87) | 0.84 (0.81 / 0.88) | 0.57 (0.54 / 0.60) | 0.57 (0.56 / 0.58) | 0.17 (0.21 / 0.13) | 0.16 (0.19 / 0.12) |
| feedback controller to the given gap | 0.84 (0.86 / 0.82) | 0.18 (0.14 / 0.22) | 0.84 (0.86 / 0.82) | 0.18 (0.13 / 0.22) | 0.16 (0.14 / 0.18) | 0.82 (0.86 / 0.78) |
| rule: straight to the given gap, held residual | 0.55 (0.59 / 0.51) | 0.64 (0.63 / 0.66) | 0.33 (0.32 / 0.33) | 0.29 (0.24 / 0.33) | 0.42 (0.38 / 0.47) | 0.33 (0.32 / 0.33) |
| fixed noise push (`noise_skills`) | 0.87 (0.86 / 0.89) | 0.87 (0.86 / 0.89) | 0.51 (0.48 / 0.53) | 0.51 (0.48 / 0.53) | 0.13 (0.14 / 0.11) | 0.13 (0.14 / 0.11) |
| fixed residual, first 5 steps (`noise_skills`) | 0.83 (0.81 / 0.84) | 0.83 (0.81 / 0.84) | 0.57 (0.54 / 0.59) | 0.57 (0.54 / 0.59) | 0.17 (0.19 / 0.16) | 0.17 (0.19 / 0.16) |

## Paired differences, points (95 % interval over training × stream) [each training]

| comparison | level | completed | followed | collisions |
|---|---|---|---|---|
| astra_noise − astra_resid | exact | -3 (-12 to +6) [-9 / +3] | -1 (-9 to +8) [-7 / +6] | +3 (-6 to +12) [+9 / -3] |
| astra_noise − astra_resid | shift8 | -2 (-11 to +6) [-7 / +2] | +0 (-9 to +9) [-7 / +7] | +7 (-2 to +16) [+16 / -1] |
| astra_noise − plain | exact | -24 (-31 to -17) [-26 / -23] | +26 (+18 to +33) [+20 / +31] | +24 (+17 to +31) [+26 / +23] |
| astra_noise − plain | shift8 | -23 (-30 to -17) [-24 / -22] | +26 (+18 to +34) [+20 / +31] | +23 (+17 to +30) [+24 / +22] |
| astra_resid − plain | exact | -22 (-28 to -15) [-17 / -27] | +26 (+15 to +36) [+27 / +26] | +22 (+15 to +28) [+17 / +27] |
| astra_resid − plain | shift8 | -21 (-28 to -15) [-18 / -24] | +26 (+15 to +36) [+27 / +24] | +16 (+10 to +22) [+9 / +23] |

## Decision rule

| test | value | passes |
|---|---|---|
| S-safe: completed at shift8, noise − residual ≥ +10 | -2 (-11 to +6) [-7 / +2] | **no** |
| S-harmless: completed, noise − plain ≥ −5, interval > −10 | -24 (-31 to -17) [-26 / -23]; -23 (-30 to -17) [-24 / -22] | **no** |
| S-follow: followed at exact, noise − residual ≥ −10 | -1 (-9 to +8) [-7 / +6] | **yes** |
| check: the choice differs between exact and shift8 in ≥ 50 % | noise 0.12, residual 0.32 | **no** |

## What Astra chose

| arm | level | size of the value (median, middle half) | no correction | until the row | displacement after 5 steps toward the command, cm |
|---|---|---|---:|---:|---:|
| **Astra → noise** | exact | 3.00 (3.00 to 3.00) | 0.00 | 1.00 | +1.35 |
| **Astra → noise** | shift8 | 3.00 (3.00 to 3.00) | 0.00 | 0.99 | +1.32 |
| **Astra → residual** | exact | 1.25 (0.60 to 1.25) | 0.00 | 0.40 | +6.25 |
| **Astra → residual** | shift8 | 1.25 (0.60 to 1.25) | 0.00 | 0.43 | +6.25 |

## Is it the noise or only the size? Episodes by realised displacement after 5 steps (both levels)

| size of the displacement | noise: n | completed | followed | residual: n | completed | followed |
|---|---:|---:|---:|---:|---:|---:|
| 0 to 0.5 cm | 40 | 0.70 | 0.33 | 0 | – | – |
| 0.5 to 1.5 cm | 149 | 0.68 | 0.50 | 1 | 0.00 | 0.00 |
| 1.5 to 3.5 cm | 123 | 0.70 | 0.62 | 152 | 0.59 | 0.51 |
| 3.5 to 7 cm | 48 | 0.81 | 0.69 | 176 | 0.87 | 0.57 |
| 7 cm and more | 0 | – | – | 31 | 0.68 | 0.65 |

## Sanity

- the policy alone gives the same gap and outcome as in the first part in 1.00, 1.00; episodes reproduced 1.00, 1.00
- Astra: 720 calls, 0 repeated, 0 values clipped

![](fig_levels.png)
