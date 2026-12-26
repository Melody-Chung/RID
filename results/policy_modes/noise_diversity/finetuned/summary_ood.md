# `noise_diversity`-OOD: ordinary vs out-of-distribution noise

OOD by the noise norm: |z|^2/n = s^2 (in-distribution 1 +- sqrt(2/n), i.e. +-0.08 for n = 320, +-0.035 for n = 1600). Per element, |z_i| > 2 sd holds for ~4.6 % of the entries of every ordinary sample (column el>2sd).

Medians over 40 states; 16 samples per condition; reference = 16 other in-distribution samples at the same state.

## pi0-LIBERO

| condition | noise z^2/n | el > 2 sd | spread cm | spread / in | Mahalanobis | share > 3 | mean shift cm | jerk / in | saturated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| in x1 | 1.00 | 4.5% | 0.58 | 1.00 | 1.5 | 6% | 0.20 | 1.00 | 0.0% |
| inflate x1.5 | 2.25 | 18.3% | 0.87 | 1.52 | 2.6 | 38% | 0.39 | 2.73 | 0.0% |
| inflate x2 | 3.99 | 31.7% | 1.24 | 2.15 | 3.7 | 69% | 0.69 | 8.08 | 0.0% |
| inflate x3 | 8.99 | 50.5% | 2.12 | 3.69 | 8.6 | 94% | 1.20 | 40.53 | 0.8% |
| shift x1.5 | 2.25 | 18.2% | 0.64 | 1.11 | 2.8 | 44% | 0.74 | 2.62 | 0.0% |
| shift x2 | 4.00 | 31.8% | 0.67 | 1.17 | 3.8 | 81% | 1.27 | 7.91 | 0.0% |

## pi0-DROID

| condition | noise z^2/n | el > 2 sd | spread cm | spread / in | Mahalanobis | share > 3 | mean shift cm | jerk / in | saturated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| in x1 | 1.01 | 4.6% | 0.60 | 1.00 | 1.6 | 6% | 0.20 | 1.00 | 0.0% |
| inflate x1.5 | 2.23 | 18.0% | 0.98 | 1.62 | 2.8 | 44% | 0.33 | 2.89 | 0.0% |
| inflate x2 | 4.01 | 31.7% | 1.93 | 3.19 | 5.1 | 81% | 0.63 | 17.81 | 0.1% |
| inflate x3 | 8.96 | 50.2% | 3.95 | 6.55 | 14.4 | 100% | 1.85 | 70.98 | 2.5% |
| shift x1.5 | 2.25 | 18.4% | 0.74 | 1.23 | 2.6 | 41% | 0.82 | 2.89 | 0.0% |
| shift x2 | 4.00 | 31.7% | 0.96 | 1.58 | 4.9 | 88% | 1.48 | 15.08 | 0.0% |

## pi0.5-DROID

| condition | noise z^2/n | el > 2 sd | spread cm | spread / in | Mahalanobis | share > 3 | mean shift cm | jerk / in | saturated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| in x1 | 0.99 | 4.5% | 0.80 | 1.00 | 1.5 | 6% | 0.20 | 1.00 | 0.0% |
| inflate x1.5 | 2.25 | 18.2% | 1.69 | 2.12 | 4.8 | 81% | 0.63 | 10.84 | 0.0% |
| inflate x2 | 4.01 | 31.7% | 3.69 | 4.63 | 11.5 | 100% | 1.31 | 37.71 | 0.9% |
| inflate x3 | 8.96 | 50.4% | 6.56 | 8.23 | 27.1 | 100% | 2.91 | 123.50 | 15.9% |
| shift x1.5 | 2.24 | 18.1% | 1.14 | 1.42 | 4.6 | 81% | 1.44 | 10.43 | 0.0% |
| shift x2 | 4.01 | 31.9% | 1.86 | 2.33 | 11.2 | 100% | 3.25 | 33.68 | 0.6% |

