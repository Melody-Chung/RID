# `retarget_rl`, placement: the named object put into the basket

pi0-LIBERO, libero_90 task 46 (told "alphabet soup"), targets cream cheese / ketchup / tomato sauce × initial states 140–149 (n = 30 per arm), direction-only commands, the trained actors of the direction-command runs (ep800, one RL seed). Until the named object is lifted the episode is the same as in the direction-command runs. After it, **steered**: the commander points 16 cm above the basket (the container phase of frs_vs_residual; the pre-registered main arms); **handoff**: nothing after the lift, pi0 alone carries and releases. Success = LIBERO's In(object, basket), within 400 steps.

Trace-based columns use the per-chunk trace (every 8 steps, body origins): a drop = the object stops being held (hand ≥ 12 cm from it or < 3 cm above its start) while carried; "away from the basket" = ≥ 10 cm from the basket centre in x/y at the last held chunk end. The basket wall top is about 15 cm above the basket origin.

## Steered to the basket after the lift (main arms)

| Arm | In the basket (95 % CI) | Cream cheese · ketchup · tomato sauce | Lifted ≤ 304 steps (old metric) | Lifted ≤ 400 | In basket / lifted | Median steps to the basket | Lifted episodes with a drop away from the basket | Peak object height while carried (median, cm above the basket origin) | Carried ≥ 20 cm | Alphabet soup in the basket |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pi0 alone | **1/30** (0.01–0.17) | 0 · 0 · 1 | 3 | 4 | 1/4 | 256.0 | 3 | 29.5 | 4/4 | 0 |
| plain DSRL | **7/30** (0.12–0.41) | 0 · 3 · 4 | 15 | 16 | 7/16 | 232.0 | 7 | 30.2 | 14/16 | 0 |
| paper FRS | **19/30** (0.46–0.78) | 10 · 6 · 3 | 26 | 26 | 19/26 | 104.0 | 7 | 19.4 | 10/26 | 0 |
| paper FRS + DSRL | **6/30** (0.10–0.37) | 5 · 1 · 0 | 24 | 25 | 6/25 | 236.0 | 21 | 18.5 | 5/25 | 0 |
| mapper | **13/30** (0.27–0.61) | 10 · 3 · 0 | 27 | 27 | 13/27 | 104.0 | 4 | 18.5 | 1/27 | 0 |
| mapper + DSRL | **12/30** (0.25–0.58) | 9 · 2 · 1 | 26 | 26 | 12/26 | 108.0 | 6 | 18.6 | 8/26 | 0 |
| residual (translation replaced) | **13/30** (0.27–0.61) | 10 · 0 · 3 | 23 | 23 | 13/23 | 104.0 | 5 | 19.5 | 11/23 | 0 |
| scaled residual 0.53 | **11/30** (0.22–0.54) | 10 · 0 · 1 | 24 | 24 | 11/24 | 104.0 | 8 | 17.8 | 5/24 | 0 |

## Handoff: nothing after the lift (pi0 alone carries and releases)

| Arm | In the basket (95 % CI) | Cream cheese · ketchup · tomato sauce | Lifted ≤ 304 steps (old metric) | Lifted ≤ 400 | In basket / lifted | Median steps to the basket | Lifted episodes with a drop away from the basket | Peak object height while carried (median, cm above the basket origin) | Carried ≥ 20 cm | Alphabet soup in the basket |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pi0 alone | **1/30** (0.01–0.17) | 0 · 0 · 1 | 3 | 4 | 1/4 | 256.0 | 3 | 29.5 | 4/4 | 0 |
| plain DSRL, actor off after the lift | **10/30** (0.19–0.51) | 0 · 3 · 7 | 15 | 16 | 10/16 | 244.0 | 3 | 29.8 | 15/16 | 0 |
| paper FRS, nothing after the lift | **19/30** (0.46–0.78) | 10 · 5 · 4 | 26 | 26 | 19/26 | 120.0 | 4 | 19.7 | 12/26 | 0 |
| paper FRS + DSRL, nothing after the lift | **16/30** (0.36–0.70) | 10 · 2 · 4 | 24 | 25 | 16/25 | 116.0 | 4 | 20.4 | 17/25 | 0 |
| mapper, nothing after the lift | **22/30** (0.56–0.86) | 10 · 4 · 8 | 27 | 27 | 22/27 | 148.0 | 3 | 20.6 | 19/27 | 0 |
| mapper + DSRL, nothing after the lift | **17/30** (0.39–0.73) | 10 · 1 · 6 | 26 | 26 | 17/26 | 128.0 | 1 | 20.3 | 15/26 | 1 |
| residual, nothing after the lift | **20/30** (0.49–0.81) | 10 · 1 · 9 | 23 | 23 | 20/23 | 136.0 | 0 | 20.1 | 15/23 | 0 |
| scaled residual 0.53, nothing after the lift | **17/30** (0.39–0.73) | 10 · 2 · 5 | 24 | 24 | 17/24 | 216.0 | 0 | 19.7 | 11/24 | 0 |

## Steered vs handoff, per method (same grasp phase, same 30 episodes)

| Method | Lifted | In basket, steered | In basket, handoff | steered only / handoff only | p | Peak height steered / handoff (cm) |
|---|---:|---:|---:|---:|---:|---:|
| plain DSRL | 16 | 7 | 10 | 1 / 4 | 0.375 | 30.2 / 29.8 |
| paper FRS | 26 | 19 | 19 | 3 / 3 | 1.000 | 19.4 / 19.7 |
| paper FRS + DSRL | 25 | 6 | 16 | 1 / 11 | 0.006 | 18.5 / 20.4 |
| mapper | 27 | 13 | 22 | 0 / 9 | 0.004 | 18.5 / 20.6 |
| mapper + DSRL | 26 | 12 | 17 | 3 / 8 | 0.227 | 18.6 / 20.3 |
| residual (translation replaced) | 23 | 13 | 20 | 0 / 7 | 0.016 | 19.5 / 20.1 |
| scaled residual 0.53 | 24 | 11 | 17 | 0 / 6 | 0.031 | 17.8 / 19.7 |

pi0 alone has no steering at all, so its two read-outs are the same run.

## Paired comparisons, steered (in the basket; exact McNemar on the 30 shared episodes)

| | first − second | first | second | first only / second only | p |
|---|---|---:|---:|---:|---:|
| primary | mapper + DSRL − paper FRS + DSRL | 12 | 6 | 7 / 1 | 0.070 |
|  | paper FRS + DSRL − paper FRS | 6 | 19 | 0 / 13 | 0.000 |
|  | mapper + DSRL − mapper | 12 | 13 | 2 / 3 | 1.000 |
|  | plain DSRL − pi0 alone | 7 | 1 | 6 / 0 | 0.031 |
|  | mapper − paper FRS | 13 | 19 | 2 / 8 | 0.109 |
|  | paper FRS − residual (translation replaced) | 19 | 13 | 9 / 3 | 0.146 |
|  | mapper − residual (translation replaced) | 13 | 13 | 3 / 3 | 1.000 |
|  | paper FRS − scaled residual 0.53 | 19 | 11 | 9 / 1 | 0.021 |
|  | mapper − scaled residual 0.53 | 13 | 11 | 3 / 1 | 0.625 |
|  | residual (translation replaced) − scaled residual 0.53 | 13 | 11 | 3 / 1 | 0.625 |
|  | paper FRS + DSRL − plain DSRL | 6 | 7 | 6 / 7 | 1.000 |
|  | mapper + DSRL − plain DSRL | 12 | 7 | 11 / 6 | 0.332 |

## Paired comparisons, handoff (in the basket; exact McNemar)

| | first − second | first | second | first only / second only | p |
|---|---|---:|---:|---:|---:|
| primary | mapper + DSRL − paper FRS + DSRL | 17 | 16 | 5 / 4 | 1.000 |
|  | paper FRS + DSRL − paper FRS | 16 | 19 | 3 / 6 | 0.508 |
|  | mapper + DSRL − mapper | 17 | 22 | 3 / 8 | 0.227 |
|  | plain DSRL − pi0 alone | 10 | 1 | 9 / 0 | 0.004 |
|  | mapper − paper FRS | 22 | 19 | 7 / 4 | 0.549 |
|  | paper FRS − residual (translation replaced) | 19 | 20 | 5 / 6 | 1.000 |
|  | mapper − residual (translation replaced) | 22 | 20 | 4 / 2 | 0.688 |
|  | paper FRS − scaled residual 0.53 | 19 | 17 | 6 / 4 | 0.754 |
|  | mapper − scaled residual 0.53 | 22 | 17 | 8 / 3 | 0.227 |
|  | residual (translation replaced) − scaled residual 0.53 | 20 | 17 | 5 / 2 | 0.453 |
|  | paper FRS + DSRL − plain DSRL | 16 | 10 | 11 / 5 | 0.210 |
|  | mapper + DSRL − plain DSRL | 17 | 10 | 13 / 6 | 0.167 |

## Other variants after the lift (against the main arm, same 30 episodes)

Same grasp phase = share of the 30 episodes where the variant and its main arm first lift the same object at the same step (must be 1.00).

| Variant | In the basket | Main arm | Variant only / main only | p | Same grasp phase |
|---|---:|---:|---:|---:|---:|
| paper FRS + DSRL, actor off after the lift | 13/30 | 6/30 | 10 / 3 | 0.092 | 1.00 |
| mapper + DSRL, actor off after the lift | 11/30 | 12/30 | 1 / 2 | 1.000 | 1.00 |
| plain DSRL, actor off after the lift | 10/30 | 7/30 | 4 / 1 | 0.375 | 1.00 |
| paper FRS, nothing after the lift | 19/30 | 19/30 | 3 / 3 | 1.000 | 1.00 |
| mapper, nothing after the lift | 22/30 | 13/30 | 9 / 0 | 0.004 | 1.00 |
| residual, nothing after the lift | 20/30 | 13/30 | 7 / 0 | 0.016 | 1.00 |
| paper FRS + DSRL, nothing after the lift | 16/30 | 6/30 | 11 / 1 | 0.006 | 1.00 |
| mapper + DSRL, nothing after the lift | 17/30 | 12/30 | 8 / 3 | 0.227 | 1.00 |
| scaled residual 0.53, nothing after the lift | 17/30 | 11/30 | 6 / 0 | 0.031 | 1.00 |

## Where the episodes end (from the trace)

Last time the object left the hand: ≥ 10 cm from the basket centre in x/y = "dropped on the way", closer = "let go at the basket, not in".

| Arm | placed | dropped on the way | let go at the basket, not in | still holding at step 400 | other object lifted | not lifted |
|---|---:|---:|---:|---:|---:|---:|
| pi0 alone | 1 | 2 | 0 | 1 | 15 | 11 |
| plain DSRL | 7 | 6 | 1 | 2 | 9 | 5 |
| paper FRS | 19 | 2 | 0 | 5 | 0 | 4 |
| paper FRS + DSRL | 6 | 17 | 0 | 2 | 0 | 5 |
| mapper | 13 | 2 | 10 | 2 | 0 | 3 |
| mapper + DSRL | 12 | 1 | 7 | 6 | 0 | 4 |
| residual (translation replaced) | 13 | 3 | 1 | 6 | 0 | 7 |
| scaled residual 0.53 | 11 | 6 | 6 | 1 | 0 | 6 |
| paper FRS + DSRL, actor off after the lift | 13 | 6 | 1 | 5 | 0 | 5 |
| mapper + DSRL, actor off after the lift | 11 | 4 | 8 | 3 | 0 | 4 |
| plain DSRL, actor off after the lift | 10 | 2 | 1 | 3 | 9 | 5 |
| paper FRS, nothing after the lift | 19 | 6 | 0 | 1 | 0 | 4 |
| mapper, nothing after the lift | 22 | 2 | 2 | 1 | 0 | 3 |
| residual, nothing after the lift | 20 | 0 | 1 | 2 | 0 | 7 |
| paper FRS + DSRL, nothing after the lift | 16 | 5 | 1 | 3 | 0 | 5 |
| mapper + DSRL, nothing after the lift | 17 | 2 | 6 | 1 | 0 | 4 |
| scaled residual 0.53, nothing after the lift | 17 | 2 | 5 | 0 | 0 | 6 |

## Sanity

| Arm | same noise twice | old grasp evaluation repeated: same lift step / same lift outcome (n) | old named lifts | In(alphabet soup) = env success |
|---|---:|---:|---:|---:|
| pi0 alone | 0 | 1.00 / 1.00 (30) | 3 | 1.000 |
| plain DSRL | 0 | 0.50 / 0.77 (30) | 12 | 1.000 |
| paper FRS | 0 | 1.00 / 1.00 (30) | 26 | 1.000 |
| paper FRS + DSRL | 0 | 0.50 / 0.83 (30) | 25 | 1.000 |
| mapper | 0 | 1.00 / 1.00 (30) | 27 | 1.000 |
| mapper + DSRL | 0 | 0.43 / 0.90 (30) | 25 | 1.000 |
| residual (translation replaced) | 0 | 1.00 / 1.00 (30) | 23 | 1.000 |
| scaled residual 0.53 | 0 | – (0) | – | 1.000 |
| paper FRS + DSRL, actor off after the lift | 0 | 0.50 / 0.83 (30) | 25 | 1.000 |
| mapper + DSRL, actor off after the lift | 0 | 0.43 / 0.90 (30) | 25 | 1.000 |
| plain DSRL, actor off after the lift | 0 | 0.50 / 0.77 (30) | 12 | 1.000 |
| paper FRS, nothing after the lift | 0 | 1.00 / 1.00 (30) | 26 | 1.000 |
| mapper, nothing after the lift | 0 | 1.00 / 1.00 (30) | 27 | 1.000 |
| residual, nothing after the lift | 0 | 1.00 / 1.00 (30) | 23 | 1.000 |
| paper FRS + DSRL, nothing after the lift | 0 | 0.50 / 0.83 (30) | 25 | 1.000 |
| mapper + DSRL, nothing after the lift | 0 | 0.43 / 0.90 (30) | 25 | 1.000 |
| scaled residual 0.53, nothing after the lift | 0 | – (0) | – | 1.000 |

DSRL arms: the old evaluation called the actor on a batch of episodes; this one calls it one episode at a time, and the torch CPU actor's output differs by up to 7e-7 with the batch size, which long episodes amplify (FRS_PAPER.md, amendment 1). Arms without an actor repeat the old grasp evaluation exactly.

![placement](fig_place.png)

