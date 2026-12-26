# `vlm_planner`, four tasks: Astra live, success per task

| task | n | pi0 alone | Astra + noise | Astra + residual | noise vs pi0: p | residual vs pi0: p | residual vs noise: only residual / only noise, p |
|---|---:|---|---|---|---:|---:|---|
| LIBERO-Object: soup -> basket (seen) | 50 | 50/50 = 1.00 (0.93–1.00) | 50/50 = 1.00 (0.93–1.00) | 49/50 = 0.98 (0.90–1.00) | 1 | 1 | 0 / 1, 1 |
| LIBERO-Object: ketchup -> basket (seen) | 50 | 50/50 = 1.00 (0.93–1.00) | 44/50 = 0.88 (0.76–0.94) | 38/50 = 0.76 (0.63–0.86) | 0.031 | 0.00049 | 5 / 11, 0.21 |
| LIBERO-90: soup -> basket (unseen) | 50 | 11/50 = 0.22 (0.13–0.35) | 50/50 = 1.00 (0.93–1.00) | 49/50 = 0.98 (0.90–1.00) | 3.6e-12 | 7.3e-12 | 0 / 1, 1 |
| LIBERO-90: ketchup -> tray (unseen) | 50 | 0/50 = 0.00 (0.00–0.07) | 45/50 = 0.90 (0.79–0.96) | 45/50 = 0.90 (0.79–0.96) | 5.7e-14 | 5.7e-14 | 4 / 4, 1 |
| LIBERO-Goal: bowl -> plate, stopped early (seen) | 30 | 28/30 = 0.93 (0.79–0.98) | 12/30 = 0.40 (0.25–0.58) | 15/30 = 0.50 (0.33–0.67) | 3.1e-05 | 0.00098 | 8 / 5, 0.58 |

Pooled over the tasks without the bowl, same starts (exact McNemar): Astra + noise vs pi0 alone: 84 vs 6, p = 1.1e-18; Astra + residual vs pi0 alone: 83 vs 13, p = 1.2e-13; Astra + residual vs Astra + noise: 9 vs 17, p = 0.17.

| task | arm | median steps of the successes | Astra calls per episode | failed starts |
|---|---|---:|---:|---|
| LIBERO-Object: soup -> basket | pi0 alone | 140 | 0.0 | [] |
| LIBERO-Object: soup -> basket | Astra + noise | 124 | 14.2 | [] |
| LIBERO-Object: soup -> basket | Astra + residual | 118 | 14.1 | [103] |
| LIBERO-Object: ketchup -> basket | pi0 alone | 150 | 0.0 | [] |
| LIBERO-Object: ketchup -> basket | Astra + noise | 113 | 14.9 | [102, 105, 109, 111, 114, 147] |
| LIBERO-Object: ketchup -> basket | Astra + residual | 110 | 17.3 | [112, 113, 114, 120, 121, 125, 127, 133, 139, 143, 144, 146] |
| LIBERO-90: soup -> basket | pi0 alone | 190 | 0.0 | 39 starts |
| LIBERO-90: soup -> basket | Astra + noise | 102 | 11.6 | [] |
| LIBERO-90: soup -> basket | Astra + residual | 102 | 12.4 | [140] |
| LIBERO-90: ketchup -> tray | pi0 alone | – | 0.0 | 50 starts |
| LIBERO-90: ketchup -> tray | Astra + noise | 142 | 15.3 | [109, 114, 128, 129, 140] |
| LIBERO-90: ketchup -> tray | Astra + residual | 136 | 15.6 | [103, 108, 125, 129, 148] |
| LIBERO-Goal: bowl -> plate, stopped early | pi0 alone | 80 | 0.0 | [105, 113] |
| LIBERO-Goal: bowl -> plate, stopped early | Astra + noise | 313 | 31.8 | 18 starts |
| LIBERO-Goal: bowl -> plate, stopped early | Astra + residual | 349 | 32.0 | 15 starts |

Brackets: Wilson 95 % interval. Seeds 100–149 = the 50 official start states.
