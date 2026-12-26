# `prompt_steering` B: Astra demonstration -> inversion (arm=direct, sigma_exec=0.3)

Task 58, model gpt-6-astra/medium, inversion perstep_fp

| seed | success | steps | LLM calls |
|---:|---:|---:|---:|
| 100 | True | 264 | 18 |

Chunks analysed: 33; with a correction > 0.5 cm: 31 (median |correction| 3.55 cm)

## Does some noise reproduce the corrected chunk?

- median recon error |decode(z*) - a*|: 0.006 cm (moving chunks), gripper reproduced in 100%

## Is the inverted noise out of distribution?

N(0, I) with n=1600: |z|^2/n = 1.00 +- 0.035 (chi z-score within +-3). zc = inversion of pi0's own chunk (control).

| noise | median abs z^2/n | p90 | median chi z | share abs z>3 | active block z^2/n |
|---|---:|---:|---:|---:|---:|
| z0 sampled | 0.986 | 1.050 | -0.4 | 0.0025 | 1.04 |
| zc = inv(base) | 0.981 | 1.088 | -0.5 | 0.0056 | 0.61 |
| z* = inv(a*) | 1.485 | 1.920 | +13.7 | 0.0312 | 2.85 |

- |z* - zc| median 37.1 (|z| itself is ~40); share of it in rows 0-9 / dims 0-6: 0.14

## Is the corrected ACTION inside pi0's sample cloud? (16 samples, 8-step displacement)

- pi0 sample spread (sd per axis, median): [0.33, 0.27, 0.42] cm
- Mahalanobis: base 1.8, corrected a* 12.8 (p90 24.4); share of a* within Mahalanobis 3: 0%
- nearest pi0 sample to a*: median 3.35 cm

## Noise near z*: does the correct behaviour survive?

retention = projection of (decoded - base) on the correction / |correction|^2 (1 = full correction kept); control = the same sigma around z0.

| sigma | retention near z* | control around z0 | spread near z* cm | natural spread cm | gripper ok near z* |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 1.00 | 0.00 | 0.08 | 0.05 | 100% |
| 0.3 | 1.00 | 0.00 | 0.22 | 0.15 | 100% |
| 0.6 | 1.01 | 0.00 | 0.45 | 0.29 | 100% |
| 1.0 | 1.06 | 0.00 | 0.73 | 0.47 | 98% |

## Back into the typical set

- z* radially scaled to abs z^2/n = 1: retention 0.71
- z0 + (z* - zc) (the inverted correction moved onto pi0's own noise): retention 1.02, its abs z^2/n 1.85
