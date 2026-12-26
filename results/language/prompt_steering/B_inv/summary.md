# `prompt_steering` B: Astra demonstration -> inversion (arm=inv, sigma_exec=0.3)

Task 58, model gpt-6-astra/medium, inversion perstep_fp

| seed | success | steps | LLM calls |
|---:|---:|---:|---:|
| 100 | True | 192 | 17 |
| 101 | True | 392 | 27 |
| 102 | True | 272 | 21 |

Chunks analysed: 107; with a correction > 0.5 cm: 97 (median |correction| 4.88 cm)

## Does some noise reproduce the corrected chunk?

- median recon error |decode(z*) - a*|: 0.007 cm (moving chunks), gripper reproduced in 100%

## Is the inverted noise out of distribution?

N(0, I) with n=1600: |z|^2/n = 1.00 +- 0.035 (chi z-score within +-3). zc = inversion of pi0's own chunk (control).

| noise | median abs z^2/n | p90 | median chi z | share abs z>3 | active block z^2/n |
|---|---:|---:|---:|---:|---:|
| z0 sampled | 1.002 | 1.055 | +0.1 | 0.0025 | 1.00 |
| zc = inv(base) | 1.014 | 1.247 | +0.4 | 0.0075 | 0.63 |
| z* = inv(a*) | 1.665 | 2.229 | +18.8 | 0.0350 | 4.26 |

- |z* - zc| median 39.4 (|z| itself is ~40); share of it in rows 0-9 / dims 0-6: 0.18

## Is the corrected ACTION inside pi0's sample cloud? (16 samples, 8-step displacement)

- pi0 sample spread (sd per axis, median): [0.27, 0.27, 0.44] cm
- Mahalanobis: base 1.6, corrected a* 16.1 (p90 28.9); share of a* within Mahalanobis 3: 0%
- nearest pi0 sample to a*: median 4.48 cm

## Noise near z*: does the correct behaviour survive?

retention = projection of (decoded - base) on the correction / |correction|^2 (1 = full correction kept); control = the same sigma around z0.

| sigma | retention near z* | control around z0 | spread near z* cm | natural spread cm | gripper ok near z* |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 1.00 | 0.00 | 0.07 | 0.06 | 100% |
| 0.3 | 1.01 | 0.00 | 0.20 | 0.16 | 100% |
| 0.6 | 1.02 | 0.00 | 0.40 | 0.30 | 100% |
| 1.0 | 1.05 | 0.01 | 0.70 | 0.55 | 99% |

## Back into the typical set

- z* radially scaled to abs z^2/n = 1: retention 0.65
- z0 + (z* - zc) (the inverted correction moved onto pi0's own noise): retention 1.01, its abs z^2/n 1.96
