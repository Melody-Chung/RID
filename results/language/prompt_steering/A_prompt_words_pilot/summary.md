# `prompt_steering` A: prompt as primitive (modifier word -> action effect -> noise)

States: train 3, test 3; K=8 noises per state; inversion perstep_fp; first 8 steps.

da = decode(z | modified) - decode(z | base), same z. x, y, z in cm over 8 steps; g = mean gripper action change.
Consistency = mean pairwise cosine of the per-state da (xyz) across states (1 = same direction everywhere).

## 1. What the word does to pi0's actions (all states)

| family | word | median dx | median dy | median dz | median dg | median abs move cm | states with move>0.5cm | consistency cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bare | forward | +0.45 | -0.44 | +0.37 | +0.00 | 0.88 | 67% | 0.48 |
| obj | forward | +0.09 | -0.13 | -0.06 | +0.00 | 0.27 | 33% | 0.42 |
| obj | backward | +0.09 | -0.18 | -0.16 | +0.00 | 0.31 | 33% | 0.41 |
| obj | left | +0.05 | -0.21 | -0.10 | +0.00 | 0.29 | 17% | 0.32 |
| obj | right | +0.03 | -0.15 | -0.09 | +0.00 | 0.26 | 17% | 0.26 |
| obj | up | +0.05 | -0.25 | -0.02 | +0.00 | 0.28 | 33% | 0.34 |
| obj | down | +0.10 | -0.17 | -0.02 | +0.00 | 0.32 | 33% | 0.27 |

## 2. The word effect as a noise offset (train states)

recon = |decode(inv_base(B) | base) - B| over 8 steps (cm): can the base prompt reproduce the modified action at all.
|z|^2/n: N(0, I) gives 1.0. active = share of dz energy in rows 0-9, dims 0-6. split-half cos = cosine between templates from two halves of the train states.

| family | word | median recon cm | dz norm | active share | inv(B) abs z^2/n | inv(A) abs z^2/n | split-half cos | template norm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bare | forward | 0.00 | 32.3 | 0.02 | 1.18 | 1.19 | -0.06 | 7.2 |
| obj | forward | 0.00 | 35.2 | 0.02 | 1.03 | 0.99 | 0.03 | 8.5 |
| obj | backward | 0.00 | 34.8 | 0.02 | 1.03 | 0.99 | 0.06 | 8.7 |
| obj | left | 0.00 | 35.2 | 0.02 | 1.04 | 0.99 | 0.04 | 8.4 |
| obj | right | 0.00 | 35.0 | 0.02 | 1.03 | 0.99 | 0.05 | 8.5 |
| obj | up | 0.00 | 35.3 | 0.02 | 1.03 | 0.99 | 0.06 | 8.6 |
| obj | down | 0.00 | 34.9 | 0.02 | 1.02 | 0.99 | 0.05 | 8.6 |

## 3. Transfer: frozen template at held-out states

cos = cosine (xyz) between the template's effect and the word's TRUE effect at that state; ratio = projection of the effect on the true da / |da|. Medians over test states with |da| > 0.5 cm.

| family | word | test states | transfer cos | transfer ratio | random cos | random ratio | task-prompt cos | task-prompt ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bare | forward | 3 | 0.94 | 0.32 | 0.59 | 0.03 | 0.97 | 0.17 |
| obj | forward | 1 | 0.95 | 0.13 | -0.65 | -0.15 | 0.67 | 0.09 |
| obj | backward | 1 | 0.86 | 0.15 | 0.01 | 0.00 | 0.76 | 0.13 |
| obj | left | 0 | nan | nan | nan | nan | nan | nan |
| obj | right | 1 | -0.84 | -0.10 | -0.80 | -0.24 | -0.84 | -0.08 |
| obj | up | 1 | 0.96 | 0.10 | 0.99 | 0.31 | 0.73 | 0.08 |
| obj | down | 1 | 0.99 | 0.09 | 0.89 | 0.11 | 0.95 | 0.06 |
