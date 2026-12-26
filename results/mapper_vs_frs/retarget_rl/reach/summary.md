# `retarget_rl` step 0: how far can each knob move pi0's grasp point? (pi0-LIBERO, closed loop)

A controller steers only the hand's x/y toward a target g at every 8-step re-plan, until pi0 first closes the gripper; then pi0 runs alone. Close point = hand x/y at that first close. Hit = close point within 2 cm of g. Shift = close point minus pi0-alone's close point (same initial state), along the asked direction. Typicality |z|²/n over the 7 action dims while steering: 1 ± 0.05 for N(0, I).

Sanity: 

## pi0 alone (reference)

| task | initial states | closes the gripper | lifts something | task success |
|---|---:|---|---|---|
| 46 | 1 | 1.00 (1/1) | 0.00 (0/1) | 0.00 (0/1) |

## Reach: offset targets (pooled over 4 directions and both tasks)

| knob | asked (cm) | median shift (cm, n) | median error to g (cm) | pi0 alone's error to g (cm) | hit | closes | lifts something | typicality | mean asked offset \|u\| (action units) |
|---|---:|---|---:|---:|---|---|---|---:|---:|
| noise selection (16 typical) | 2 | 0.4 (2) | 1.9 | 5.6 | 0.50 (1/2) | 1.00 (2/2) | 1.00 (2/2) | 1.02 | 0.00 |
| noise selection (16 typical) | 4 | 0.6 (2) | 4.0 | 6.6 | 0.00 (0/2) | 1.00 (2/2) | 0.50 (1/2) | 1.05 | 0.00 |
| noise selection (16 typical) | 8 | 1.0 (1) | 6.2 | 8.2 | 0.00 (0/1) | 1.00 (1/1) | 0.00 (0/1) | 1.05 | 0.00 |
| noise push (OOD allowed) | 2 | 2.0 (2) | 0.8 | 5.6 | 1.00 (2/2) | 1.00 (2/2) | 1.00 (2/2) | 4.25 | 0.33 |
| noise push (OOD allowed) | 4 | 4.0 (2) | 1.4 | 6.6 | 1.00 (2/2) | 1.00 (2/2) | 0.50 (1/2) | 4.05 | 0.33 |
| noise push (OOD allowed) | 8 | 5.1 (1) | 1.4 | 8.2 | 1.00 (1/1) | 1.00 (1/1) | 1.00 (1/1) | 5.20 | 0.37 |
| residual | 2 | 2.2 (2) | 0.8 | 5.6 | 1.00 (2/2) | 1.00 (2/2) | 1.00 (2/2) | 1.04 | 0.30 |
| residual | 4 | 4.6 (2) | 0.6 | 6.6 | 1.00 (2/2) | 1.00 (2/2) | 0.50 (1/2) | 1.04 | 0.31 |
| residual | 8 | 5.2 (1) | 1.3 | 8.2 | 1.00 (1/1) | 1.00 (1/1) | 0.00 (0/1) | 1.04 | 0.38 |

### Per direction, 8 cm (median shift cm / hit rate)

| task | knob | +x | -x | +y | -y |
|---|---|---|---|---|---|
| 46 | noise selection (16 typical) | 1.0 / 0.00 | - | - | - |
| 46 | noise push (OOD allowed) | 5.1 / 1.00 | - | - | - |
| 46 | residual | 5.2 / 1.00 | - | - | - |

## Pointing at pi0's own object

| task | knob | error to object (cm) | lifts the object | task success | pi0 alone success |
|---|---|---:|---|---|---|
| 46 | noise selection (16 typical) | 0.8 | 1.00 (1/1) | 1.00 (1/1) | 0.00 (0/1) |
| 46 | noise push (OOD allowed) | 1.1 | 1.00 (1/1) | 1.00 (1/1) | 0.00 (0/1) |
| 46 | residual | 1.1 | 1.00 (1/1) | 1.00 (1/1) | 0.00 (0/1) |

## Pointing at another object ("grasp that one")

| task | knob | targets | error to object (cm) | hit | lifts the named object | lifts the task's object instead |
|---|---|---:|---:|---|---|---|

## Decision (DESIGN.md rule)

noise push hits 8 cm targets at 1.00 vs residual 1.00 (≥ 0.8×): f can output noise alone; compare lift rates next.

