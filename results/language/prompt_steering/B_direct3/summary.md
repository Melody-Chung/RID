# `prompt_steering` B: Astra demonstration -> inversion (arm=direct, sigma_exec=0.3)

Task 58, model gpt-6-astra/medium, inversion perstep_fp

| seed | success | steps | LLM calls |
|---:|---:|---:|---:|
| 101 | True | 168 | 14 |
| 102 | True | 240 | 18 |

Chunks analysed: 51; with a correction > 0.5 cm: 46 (median |correction| 3.82 cm)

## Does some noise reproduce the corrected chunk?

- median recon error |decode(z*) - a*|: 0.006 cm (moving chunks), gripper reproduced in 100%

## Is the inverted noise out of distribution?

N(0, I) with n=1600: |z|^2/n = 1.00 +- 0.035 (chi z-score within +-3). zc = inversion of pi0's own chunk (control).

| noise | median abs z^2/n | p90 | median chi z | share abs z>3 | active block z^2/n |
|---|---:|---:|---:|---:|---:|
| z0 sampled | 1.012 | 1.057 | +0.3 | 0.0031 | 1.01 |
| zc = inv(base) | 1.027 | 1.227 | +0.8 | 0.0072 | 0.61 |
| z* = inv(a*) | 1.598 | 2.148 | +16.9 | 0.0353 | 4.04 |

- |z* - zc| median 39.8 (|z| itself is ~40); share of it in rows 0-9 / dims 0-6: 0.17

## Is the corrected ACTION inside pi0's sample cloud? (16 samples, 8-step displacement)

- pi0 sample spread (sd per axis, median): [0.26, 0.33, 0.37] cm
- Mahalanobis: base 1.7, corrected a* 13.9 (p90 27.3); share of a* within Mahalanobis 3: 0%
- nearest pi0 sample to a*: median 3.31 cm

## Noise near z*: does the correct behaviour survive?

retention = projection of (decoded - base) on the correction / |correction|^2 (1 = full correction kept); control = the same sigma around z0.

| sigma | retention near z* | control around z0 | spread near z* cm | natural spread cm | gripper ok near z* |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 1.00 | -0.00 | 0.06 | 0.05 | 100% |
| 0.3 | 1.01 | 0.00 | 0.18 | 0.15 | 100% |
| 0.6 | 1.01 | -0.00 | 0.38 | 0.27 | 100% |
| 1.0 | 1.07 | 0.00 | 0.62 | 0.50 | 100% |

## Back into the typical set

- z* radially scaled to abs z^2/n = 1: retention 0.68
- z0 + (z* - zc) (the inverted correction moved onto pi0's own noise): retention 1.03, its abs z^2/n 2.02
