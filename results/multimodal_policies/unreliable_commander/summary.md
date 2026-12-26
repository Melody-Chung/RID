# `unreliable_commander`: an unreliable commander (Astra) steering the noise or a residual (D3IL Avoiding)

Policies: flow_s0_k2, flow_s1_k2, flow_s2_k2 (2,000 training steps). 90 paired episodes per arm, level and policy. One command right after a row is passed (row 1: at the start): take the neighbouring gap of the next row and reach the goal. Astra (gpt-6-astra, effort low) is asked once and sets a value and a duration. All arms of an episode share the same noise. Arms without levels use the side only, so their number is the same at every level. In brackets: each training.

## Task completed (goal line without a collision, through any gap)

| arm | exact | side only | shifted 4 cm | shifted 8 cm | degraded, pooled |
|---|---:|---:|---:|---:|---:|
| policy alone (new noise) | 0.93 (0.96 / 0.93 / 0.91) | 0.93 (0.96 / 0.93 / 0.91) | 0.93 (0.96 / 0.93 / 0.91) | 0.93 (0.96 / 0.93 / 0.91) | 0.93 (0.96 / 0.93 / 0.91) |
| **Astra → noise** | 0.88 (0.89 / 0.86 / 0.89) | 0.88 (0.86 / 0.89 / 0.89) | 0.87 (0.86 / 0.86 / 0.89) | 0.87 (0.86 / 0.86 / 0.89) | 0.87 (0.86 / 0.87 / 0.89) |
| **Astra → residual** | 0.83 (0.79 / 0.87 / 0.84) | 0.83 (0.77 / 0.89 / 0.82) | 0.83 (0.80 / 0.87 / 0.81) | 0.83 (0.81 / 0.88 / 0.81) | 0.83 (0.79 / 0.88 / 0.81) |
| rule: straight to the given gap, held residual | 0.58 (0.59 / 0.51 / 0.64) | – | 0.66 (0.67 / 0.66 / 0.64) | 0.68 (0.63 / 0.66 / 0.74) | 0.67 (0.65 / 0.66 / 0.69) |
| feedback controller to the given gap | 0.83 (0.86 / 0.82 / 0.80) | – | 0.64 (0.64 / 0.61 / 0.66) | 0.20 (0.14 / 0.22 / 0.22) | 0.42 (0.39 / 0.42 / 0.44) |
| fixed noise push (`noise_skills`) | 0.87 (0.86 / 0.89 / 0.87) | 0.87 (0.86 / 0.89 / 0.87) | 0.87 (0.86 / 0.89 / 0.87) | 0.87 (0.86 / 0.89 / 0.87) | 0.87 (0.86 / 0.89 / 0.87) |
| fixed residual, first 5 steps (`noise_skills`) | 0.83 (0.81 / 0.84 / 0.82) | 0.83 (0.81 / 0.84 / 0.82) | 0.83 (0.81 / 0.84 / 0.82) | 0.83 (0.81 / 0.84 / 0.82) | 0.83 (0.81 / 0.84 / 0.82) |
| fixed residual, held (`noise_skills`) | 0.61 (0.58 / 0.62 / 0.64) | 0.61 (0.58 / 0.62 / 0.64) | 0.61 (0.58 / 0.62 / 0.64) | 0.61 (0.58 / 0.62 / 0.64) | 0.61 (0.58 / 0.62 / 0.64) |

## Command followed (task completed through the commanded gap)

| arm | exact | side only | shifted 4 cm | shifted 8 cm | degraded, pooled |
|---|---:|---:|---:|---:|---:|
| policy alone (new noise) | 0.27 (0.30 / 0.28 / 0.23) | 0.27 (0.30 / 0.28 / 0.23) | 0.27 (0.30 / 0.28 / 0.23) | 0.27 (0.30 / 0.28 / 0.23) | 0.27 (0.30 / 0.28 / 0.23) |
| **Astra → noise** | 0.53 (0.49 / 0.56 / 0.54) | 0.53 (0.50 / 0.54 / 0.54) | 0.52 (0.48 / 0.57 / 0.52) | 0.54 (0.49 / 0.59 / 0.53) | 0.53 (0.49 / 0.57 / 0.53) |
| **Astra → residual** | 0.58 (0.54 / 0.60 / 0.59) | 0.54 (0.49 / 0.57 / 0.58) | 0.57 (0.53 / 0.57 / 0.60) | 0.57 (0.56 / 0.58 / 0.59) | 0.56 (0.53 / 0.57 / 0.59) |
| rule: straight to the given gap, held residual | 0.37 (0.32 / 0.33 / 0.44) | – | 0.37 (0.36 / 0.38 / 0.39) | 0.31 (0.24 / 0.33 / 0.37) | 0.34 (0.30 / 0.36 / 0.38) |
| feedback controller to the given gap | 0.83 (0.86 / 0.82 / 0.80) | – | 0.64 (0.64 / 0.61 / 0.66) | 0.19 (0.13 / 0.22 / 0.22) | 0.41 (0.39 / 0.42 / 0.44) |
| fixed noise push (`noise_skills`) | 0.51 (0.48 / 0.53 / 0.52) | 0.51 (0.48 / 0.53 / 0.52) | 0.51 (0.48 / 0.53 / 0.52) | 0.51 (0.48 / 0.53 / 0.52) | 0.51 (0.48 / 0.53 / 0.52) |
| fixed residual, first 5 steps (`noise_skills`) | 0.60 (0.54 / 0.59 / 0.67) | 0.60 (0.54 / 0.59 / 0.67) | 0.60 (0.54 / 0.59 / 0.67) | 0.60 (0.54 / 0.59 / 0.67) | 0.60 (0.54 / 0.59 / 0.67) |
| fixed residual, held (`noise_skills`) | 0.44 (0.36 / 0.48 / 0.50) | 0.44 (0.36 / 0.48 / 0.50) | 0.44 (0.36 / 0.48 / 0.50) | 0.44 (0.36 / 0.48 / 0.50) | 0.44 (0.36 / 0.48 / 0.50) |

## Collisions

| arm | exact | side only | shifted 4 cm | shifted 8 cm | degraded, pooled |
|---|---:|---:|---:|---:|---:|
| policy alone (new noise) | 0.07 (0.04 / 0.07 / 0.09) | 0.07 (0.04 / 0.07 / 0.09) | 0.07 (0.04 / 0.07 / 0.09) | 0.07 (0.04 / 0.07 / 0.09) | 0.07 (0.04 / 0.07 / 0.09) |
| **Astra → noise** | 0.12 (0.11 / 0.14 / 0.11) | 0.12 (0.14 / 0.11 / 0.11) | 0.13 (0.14 / 0.14 / 0.11) | 0.13 (0.14 / 0.14 / 0.11) | 0.13 (0.14 / 0.13 / 0.11) |
| **Astra → residual** | 0.17 (0.21 / 0.13 / 0.16) | 0.17 (0.23 / 0.11 / 0.18) | 0.17 (0.20 / 0.13 / 0.19) | 0.17 (0.19 / 0.12 / 0.19) | 0.17 (0.21 / 0.12 / 0.19) |
| rule: straight to the given gap, held residual | 0.40 (0.38 / 0.47 / 0.34) | – | 0.33 (0.29 / 0.33 / 0.36) | 0.30 (0.32 / 0.33 / 0.24) | 0.31 (0.31 / 0.33 / 0.30) |
| feedback controller to the given gap | 0.17 (0.14 / 0.18 / 0.20) | – | 0.36 (0.36 / 0.39 / 0.34) | 0.80 (0.86 / 0.78 / 0.78) | 0.58 (0.61 / 0.58 / 0.56) |
| fixed noise push (`noise_skills`) | 0.13 (0.14 / 0.11 / 0.13) | 0.13 (0.14 / 0.11 / 0.13) | 0.13 (0.14 / 0.11 / 0.13) | 0.13 (0.14 / 0.11 / 0.13) | 0.13 (0.14 / 0.11 / 0.13) |
| fixed residual, first 5 steps (`noise_skills`) | 0.17 (0.19 / 0.16 / 0.18) | 0.17 (0.19 / 0.16 / 0.18) | 0.17 (0.19 / 0.16 / 0.18) | 0.17 (0.19 / 0.16 / 0.18) | 0.17 (0.19 / 0.16 / 0.18) |
| fixed residual, held (`noise_skills`) | 0.38 (0.42 / 0.37 / 0.36) | 0.38 (0.42 / 0.37 / 0.36) | 0.38 (0.42 / 0.37 / 0.36) | 0.38 (0.42 / 0.37 / 0.36) | 0.38 (0.42 / 0.37 / 0.36) |

## Paired differences, points (95 % interval over training × stream) [each training]

| comparison | level | task completed | command followed | collisions |
|---|---|---|---|---|
| astra_noise − astra_resid | exact | +4 (-2 to +11) [+10 / -1 / +4] | -5 (-13 to +3) [-6 / -4 / -4] | -4 (-11 to +2) [-10 / +1 / -4] |
| astra_noise − astra_resid | side only | +5 (-1 to +11) [+9 / +0 / +7] | -1 (-10 to +7) [+1 / -2 / -3] | -5 (-11 to +1) [-9 / +0 / -7] |
| astra_noise − astra_resid | shifted 4 cm | +4 (-2 to +10) [+6 / -1 / +8] | -4 (-12 to +3) [-6 / +0 / -8] | -4 (-10 to +2) [-6 / +1 / -8] |
| astra_noise − astra_resid | shifted 8 cm | +3 (-3 to +10) [+4 / -2 / +8] | -4 (-12 to +5) [-7 / +1 / -6] | -3 (-10 to +3) [-4 / +2 / -8] |
| astra_noise − astra_resid | **degraded, pooled** | +4 (-2 to +10) [+6 / -1 / +7] | -3 (-11 to +5) [-4 / -0 / -6] | -4 (-10 to +2) [-6 / +1 / -7] |
| astra_noise − plain | exact | -6 (-10 to -1) [-7 / -8 / -2] | +26 (+20 to +32) [+19 / +28 / +31] | +6 (+1 to +10) [+7 / +8 / +2] |
| astra_noise − plain | side only | -6 (-10 to -1) [-10 / -4 / -2] | +26 (+20 to +32) [+20 / +27 / +31] | +6 (+1 to +10) [+10 / +4 / +2] |
| astra_noise − plain | shifted 4 cm | -7 (-11 to -2) [-10 / -8 / -2] | +25 (+19 to +31) [+18 / +29 / +29] | +7 (+2 to +11) [+10 / +8 / +2] |
| astra_noise − plain | shifted 8 cm | -7 (-12 to -2) [-10 / -8 / -2] | +27 (+20 to +33) [+19 / +31 / +30] | +7 (+2 to +12) [+10 / +8 / +2] |
| astra_noise − plain | **degraded, pooled** | -6 (-11 to -2) [-10 / -7 / -2] | +26 (+20 to +32) [+19 / +29 / +30] | +6 (+2 to +11) [+10 / +7 / +2] |
| astra_resid − plain | exact | -10 (-16 to -4) [-17 / -7 / -7] | +31 (+22 to +39) [+24 / +32 / +36] | +10 (+4 to +16) [+17 / +7 / +7] |
| astra_resid − plain | side only | -11 (-16 to -5) [-19 / -4 / -9] | +27 (+19 to +36) [+19 / +29 / +34] | +11 (+5 to +16) [+19 / +4 / +9] |
| astra_resid − plain | shifted 4 cm | -11 (-16 to -5) [-16 / -7 / -10] | +30 (+21 to +38) [+23 / +29 / +37] | +11 (+5 to +16) [+16 / +7 / +10] |
| astra_resid − plain | shifted 8 cm | -10 (-15 to -4) [-14 / -6 / -10] | +30 (+22 to +39) [+26 / +30 / +36] | +10 (+4 to +15) [+14 / +6 / +10] |
| astra_resid − plain | **degraded, pooled** | -10 (-16 to -5) [-16 / -6 / -10] | +29 (+21 to +37) [+23 / +29 / +36] | +10 (+5 to +16) [+16 / +6 / +10] |
| astra_noise − push | exact | +1 (-3 to +5) [+3 / -3 / +2] | +2 (-3 to +7) [+1 / +2 / +2] | -1 (-5 to +3) [-3 / +3 / -2] |
| astra_noise − push | side only | +1 (-4 to +5) [+0 / +0 / +2] | +2 (-3 to +6) [+2 / +1 / +2] | -1 (-5 to +4) [+0 / +0 / -2] |
| astra_noise − push | shifted 4 cm | -0 (-5 to +4) [+0 / -3 / +2] | +1 (-4 to +6) [+0 / +3 / +0] | +0 (-4 to +5) [+0 / +3 / -2] |
| astra_noise − push | shifted 8 cm | -0 (-5 to +4) [+0 / -3 / +2] | +3 (-2 to +7) [+1 / +6 / +1] | +0 (-4 to +5) [+0 / +3 / -2] |
| astra_noise − push | **degraded, pooled** | +0 (-4 to +4) [+0 / -2 / +2] | +2 (-3 to +6) [+1 / +3 / +1] | +0 (-4 to +4) [+0 / +2 / -2] |
| push − res_once | exact | +4 (-2 to +11) [+4 / +4 / +4] | -9 (-17 to -1) [-7 / -6 / -14] | -4 (-11 to +2) [-4 / -4 / -4] |
| push − rule_resid | exact | +29 (+22 to +36) [+27 / +38 / +22] | +14 (+8 to +21) [+16 / +20 / +8] | -27 (-33 to -20) [-23 / -36 / -21] |
| push − rule_resid | shifted 4 cm | +21 (+15 to +28) [+19 / +23 / +22] | +14 (+8 to +20) [+12 / +16 / +13] | -20 (-26 to -13) [-14 / -22 / -22] |
| push − rule_resid | shifted 8 cm | +19 (+12 to +26) [+22 / +23 / +12] | +20 (+14 to +25) [+23 / +20 / +16] | -17 (-24 to -10) [-18 / -22 / -11] |
| push − rule_resid | **degraded, pooled** | +20 (+14 to +26) [+21 / +23 / +17] | +17 (+11 to +22) [+18 / +18 / +14] | -18 (-24 to -12) [-16 / -22 / -17] |
| push − ctrl | exact | +4 (-1 to +10) [+0 / +7 / +7] | -31 (-38 to -25) [-38 / -29 / -28] | -4 (-10 to +1) [+0 / -7 / -7] |
| push − ctrl | shifted 4 cm | +23 (+17 to +30) [+21 / +28 / +21] | -13 (-19 to -7) [-17 / -8 / -13] | -23 (-30 to -17) [-21 / -28 / -21] |
| push − ctrl | shifted 8 cm | +67 (+62 to +73) [+71 / +67 / +64] | +32 (+25 to +38) [+34 / +31 / +30] | -67 (-73 to -62) [-71 / -67 / -64] |
| push − ctrl | **degraded, pooled** | +45 (+40 to +51) [+46 / +47 / +43] | +10 (+4 to +15) [+9 / +12 / +8] | -45 (-51 to -40) [-46 / -47 / -43] |
| astra_noise − ctrl | exact | +5 (-1 to +11) [+3 / +3 / +9] | -30 (-36 to -23) [-37 / -27 / -26] | -5 (-11 to +1) [-3 / -3 / -9] |
| astra_noise − ctrl | shifted 4 cm | +23 (+16 to +30) [+21 / +24 / +23] | -11 (-18 to -5) [-17 / -4 / -13] | -23 (-30 to -16) [-21 / -24 / -23] |
| astra_noise − ctrl | shifted 8 cm | +67 (+61 to +73) [+71 / +63 / +67] | +34 (+27 to +41) [+36 / +37 / +31] | -67 (-73 to -61) [-71 / -63 / -67] |
| astra_noise − ctrl | **degraded, pooled** | +45 (+39 to +50) [+46 / +44 / +45] | +11 (+5 to +17) [+9 / +16 / +9] | -45 (-50 to -39) [-46 / -44 / -45] |

## Decision rule (ROADMAP, section 8)

| test | value | passes |
|---|---|---|
| H-safe: noise − residual, task completed, degraded (≥ +10, interval > 0, same sign in every training) | +4 (-2 to +10) [+6 / -1 / +7] | **no** |
| H-harmless: noise − policy alone, task completed, every level (≥ −5, interval > −10) | exact -6 (-10 to -1) [-7 / -8 / -2]; side only -6 (-10 to -1) [-10 / -4 / -2]; shifted 4 cm -7 (-11 to -2) [-10 / -8 / -2]; shifted 8 cm -7 (-12 to -2) [-10 / -8 / -2] | **no** |
| H-cross: command followed, residual ≥ noise at exact, noise − residual ≥ −10 degraded | exact -5 (-13 to +3) [-6 / -4 / -4]; degraded -3 (-11 to +5) [-4 / -0 / -6] | **yes** |
| H-card: right direction at 2.25 and 3 sigma ≥ 0.90; median error of the 5-step displacement ≤ 0.5 cm (new states) | 1.00; 0.50 cm | **yes** |

**Outcome by the rule: the claim is not supported on this task (H-safe fails).**

## By row (exact / degraded pooled)

| arm | row 1: completed | row 2: completed | row 3: completed | row 1: followed | row 2: followed | row 3: followed |
|---|---:|---:|---:|---:|---:|---:|
| policy alone (new noise) | 0.93 / 0.93 | 0.94 / 0.94 | 0.92 / 0.92 | 0.42 / 0.42 | 0.19 / 0.19 | 0.20 / 0.20 |
| **Astra → noise** | 0.91 / 0.91 | 0.87 / 0.86 | 0.86 / 0.85 | 0.90 / 0.90 | 0.23 / 0.26 | 0.46 / 0.43 |
| **Astra → residual** | 0.94 / 0.95 | 0.83 / 0.84 | 0.72 / 0.69 | 0.87 / 0.87 | 0.49 / 0.49 | 0.38 / 0.33 |
| rule: straight to the given gap, held residual | 0.54 / 0.78 | 0.60 / 0.50 | 0.60 / 0.72 | 0.52 / 0.58 | 0.37 / 0.19 | 0.21 / 0.26 |
| feedback controller to the given gap | 0.68 / 0.59 | 0.83 / 0.26 | 0.97 / 0.39 | 0.68 / 0.59 | 0.83 / 0.26 | 0.97 / 0.39 |
| fixed noise push (`noise_skills`) | 0.93 / 0.93 | 0.82 / 0.82 | 0.86 / 0.86 | 0.93 / 0.93 | 0.30 / 0.30 | 0.30 / 0.30 |
| fixed residual, first 5 steps (`noise_skills`) | 0.90 / 0.90 | 0.82 / 0.82 | 0.76 / 0.76 | 0.88 / 0.88 | 0.52 / 0.52 | 0.40 / 0.40 |
| fixed residual, held (`noise_skills`) | 0.88 / 0.88 | 0.33 / 0.33 | 0.63 / 0.63 | 0.81 / 0.81 | 0.23 / 0.23 | 0.29 / 0.29 |

## Shifted 8 cm: does the shifted target lie on an obstacle?

| arm | on an obstacle: n | completed | followed | collided | in free space: n | completed | followed | collided |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| policy alone (new noise) | 197 | 0.93 | 0.25 | 0.07 | 73 | 0.93 | 0.33 | 0.07 |
| **Astra → noise** | 197 | 0.85 | 0.46 | 0.15 | 73 | 0.92 | 0.75 | 0.08 |
| **Astra → residual** | 197 | 0.79 | 0.45 | 0.21 | 73 | 0.95 | 0.90 | 0.05 |
| rule: straight to the given gap, held residual | 197 | 0.70 | 0.20 | 0.27 | 73 | 0.62 | 0.62 | 0.37 |
| feedback controller to the given gap | 197 | 0.01 | 0.00 | 0.99 | 73 | 0.71 | 0.71 | 0.29 |

## What Astra chose

| channel | level | size of the value (median, middle half) | at the limit | no correction | until the row is passed | against the commanded side | displacement after 5 steps toward the command, cm | distance from the policy's own chunks, cm | z²/n |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Astra → noise** | exact | 2.25 (1.50 to 3.00) | 0.46 | 0.00 | 0.30 | 0.07 | +0.88 | 0.16 | 1.12 |
| **Astra → noise** | side only | 2.25 (1.50 to 3.00) | 0.40 | 0.00 | 0.22 | 0.02 | +0.79 | 0.15 | 1.10 |
| **Astra → noise** | shifted 4 cm | 2.25 (1.50 to 3.00) | 0.43 | 0.00 | 0.30 | 0.07 | +0.86 | 0.16 | 1.12 |
| **Astra → noise** | shifted 8 cm | 2.25 (1.50 to 3.00) | 0.44 | 0.00 | 0.30 | 0.04 | +0.86 | 0.15 | 1.11 |
| **Astra → residual** | exact | 1.25 (0.60 to 1.25) | 0.23 | 0.00 | 0.16 | 0.04 | +6.25 | 1.74 | 0.96 |
| **Astra → residual** | side only | 1.25 (0.60 to 1.25) | 0.23 | 0.00 | 0.16 | 0.00 | +6.25 | 1.53 | 0.96 |
| **Astra → residual** | shifted 4 cm | 1.25 (0.60 to 1.25) | 0.23 | 0.00 | 0.16 | 0.04 | +6.25 | 1.74 | 0.96 |
| **Astra → residual** | shifted 8 cm | 1.25 (0.60 to 2.50) | 0.26 | 0.00 | 0.15 | 0.02 | +6.25 | 1.75 | 0.96 |

Distance of the first steered chunk from the policy's own chunks, cm (median, exact level): policy alone (new noise) 0.10, Astra → noise 0.16, Astra → residual 1.74, rule: straight to the given gap, held residual 0.69, feedback controller to the given gap 1.88, fixed noise push (`noise_skills`) 0.12, fixed residual, first 5 steps (`noise_skills`) 1.91, fixed residual, held (`noise_skills`) 0.73.

## The map cards (mean over trainings; medians of the shifts, cm)

| value | acts for | row 1: 5 steps / at the row / commanded gap / collided | row 2: 5 steps / at the row / commanded gap / collided | row 3: 5 steps / at the row / commanded gap / collided |
|---|---|---|---|---|
| alpha 0.75 | 5 steps | +0.2 / +0.2 / 0.75 / 0.08 | +0.1 / +0.1 / 0.15 / 0.08 | +0.3 / +0.3 / 0.22 / 0.10 |
| alpha 0.75 | until the row | +0.2 / +4.4 / 0.86 / 0.07 | +0.1 / +0.9 / 0.15 / 0.08 | +0.3 / +1.1 / 0.20 / 0.09 |
| alpha 1.5 | 5 steps | +0.9 / +4.6 / 0.93 / 0.07 | +0.3 / +0.4 / 0.26 / 0.07 | +0.5 / +0.7 / 0.23 / 0.10 |
| alpha 1.5 | until the row | +0.9 / +9.0 / 1.00 / 0.05 | +0.3 / +2.2 / 0.27 / 0.17 | +0.5 / +3.0 / 0.23 / 0.14 |
| alpha 2.25 | 5 steps | +1.8 / +6.4 / 0.98 / 0.08 | +0.6 / +0.7 / 0.31 / 0.07 | +0.9 / +1.4 / 0.24 / 0.12 |
| alpha 2.25 | until the row | +1.8 / +10.5 / 1.00 / 0.08 | +0.6 / +2.9 / 0.30 / 0.29 | +0.9 / +6.0 / 0.28 / 0.24 |
| alpha 3 | 5 steps | +2.5 / +6.8 / 0.99 / 0.06 | +1.3 / +1.8 / 0.38 / 0.11 | +1.4 / +5.4 / 0.32 / 0.11 |
| alpha 3 | until the row | +2.5 / +11.7 / 1.00 / 0.07 | +1.3 / +10.4 / 0.29 / 0.56 | +1.4 / +11.6 / 0.26 / 0.40 |
| alpha 6 | until the row | +4.4 / +16.6 / 1.00 / 0.40 | +4.4 / +23.2 / 0.35 / 0.52 | +4.0 / +28.6 / 0.26 / 0.35 |
| Δx 0.3 | 5 steps | +1.5 / +6.7 / 0.90 / 0.05 | +1.5 / +1.2 / 0.18 / 0.25 | +1.5 / +1.0 / 0.16 / 0.17 |
| Δx 0.3 | until the row | +1.5 / +12.1 / 0.93 / 0.22 | +1.5 / +4.6 / 0.25 / 0.54 | +1.5 / +5.9 / 0.24 / 0.46 |
| Δx 0.6 | 5 steps | +3.0 / +8.3 / 0.98 / 0.07 | +3.0 / +4.9 / 0.40 / 0.38 | +3.0 / +4.0 / 0.28 / 0.31 |
| Δx 0.6 | until the row | +3.0 / +18.1 / 0.99 / 0.26 | +3.0 / +20.6 / 0.47 / 0.72 | +3.0 / +20.6 / 0.34 / 0.49 |
| Δx 1.25 | 5 steps | +6.3 / +9.8 / 0.98 / 0.10 | +6.3 / +14.8 / 0.52 / 0.26 | +6.2 / +15.7 / 0.34 / 0.40 |
| Δx 1.25 | until the row | +6.3 / +21.2 / 1.00 / 0.50 | +6.3 / +25.2 / 0.36 / 0.69 | +6.3 / +28.7 / 0.31 / 0.31 |
| Δx 2.5 | 5 steps | +12.5 / +12.0 / 0.88 / 0.20 | +12.5 / +24.6 / 0.28 / 0.49 | +12.5 / +29.7 / 0.30 / 0.24 |
| Δx 2.5 | until the row | +12.5 / +22.6 / 0.53 / 0.01 | +12.5 / +37.7 / 0.29 / 0.23 | +12.5 / +36.4 / 0.27 / 0.24 |

Signs: positive = toward the commanded side. alpha 6 was not on Astra's card.

## Sanity

- reference episodes replayed: largest path difference 0.3, 0.3, 0.9 mm; `noise_skills`'s ordinary-noise arm gives the same gap and outcome in 1.00, 1.00, 0.99
- Astra: 2,160 calls, 4 repeated, 0 values clipped, 7.1 s per call (median), 5.0 million tokens

![](fig_levels.png)

![](fig_card.png)

![](fig_paths.png)
