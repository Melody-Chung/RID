# `noise_diversity` (base model): pi0.5 base vs pi0.5-DROID, noise diversity on the same DROID frames

184 droid_100 states, K = 32 noises per state (the same draws for both models: True), first 8 steps; hand displacement in cm via Panda FK from joint velocities. pi0-LIBERO and pi0-DROID columns are copied from `noise_diversity` for reference (pi0, not pi0.5).

| metric | pi0.5-DROID (fine-tuned) | pi0.5 base | pi0-DROID (`noise_diversity`) | pi0-LIBERO (`noise_diversity`) |
|---|---:|---:|---:|---:|
| median abs(mean motion) cm | 2.93 | 2.42 | 3.19 | 4.64 |
| median spread: PC1 sd cm | 0.73 | 2.74 | 0.52 | 0.55 |
| p90 spread cm | 1.88 | 4.31 | 1.27 | 1.05 |
| median spread / motion | 0.23 | 0.96 | 0.15 | 0.13 |
| states with gripper split >= 20 % | 9% | 7% | 4% | 5% |
| real choice (`primitives` def.) | 28% | 89% | 15% | 11% |
|   of which motion modes | 19% | 83% | 11% | 5% |
| scale-free bimodal or gripper split | 16% | 12% | 10% | 8% |
| choice states scored | 51 | 164 | 28 | 55 |
| noise -> mode accuracy (median) | 66% | 62% | 66% | 69% |
| majority guess (median) | 62% | 56% | 66% | 66% |
| Jacobian states | 60 | 60 | 60 | 517 |
| Jacobian same-dim share | 0.61 | 0.70 | 0.69 | 0.86 |
| Jacobian within +-2 steps | 0.73 | 0.46 | 0.84 | 0.89 |
| Jacobian gain | 0.92 | 2.07 | 1.53 | 0.76 |
| Jacobian non-linearity | 0.27 | 0.11 | 0.17 | 0.28 |
| Jacobian effective rank | 10.1 | 6.3 | 15.3 | 14.8 |
| cos(mean 8-step motion, logged) | +0.92 | +0.82 | +0.94 | - |

## Paired, state by state (base vs fine-tuned)

- spread ratio base / DROID: median 3.57 (IQR 2.21-5.09); base wider on 181/184 states, sign test p 8.5e-50
- real choice only in base: 114 states, only in DROID: 1 (p 5.6e-33)
- where the two models go: cos of their mean 8-step motions +0.93 (median, states where DROID moves > 1 cm); gap between the means 1.67 cm
- states where both models agree with the log (cos > 0.7) or the log does not move: n = 123; spread base 2.61 vs DROID 0.73 cm; real choice base 87% vs DROID 24%

## Decision rule

- fine-tuning narrows (ratio >= 1.5, p < 0.01, choice +10, base cos >= 0.8): YES
- not narrowed (ratio < 1.25, choice within 10): NO
- wider but unreliable (ratio >= 1.5, base cos < 0.8): NO
- **verdict: fine-tuning narrows the noise**

## Sanity

pi0.5-DROID (fine-tuned): same noise twice -> max diff 0, cos(first action, logged joint velocity) +0.96; pi0.5 base: same noise twice -> max diff 0, cos(first action, logged joint velocity) +0.68
- noises identical across models: True
