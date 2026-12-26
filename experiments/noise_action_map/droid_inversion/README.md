# Flow inversion on DROID policies in joint space

**In short.** Inversion is accurate on pi0.5-DROID and pi0-DROID, and a one-joint push goes to the matching noise dimension. Human demonstrations invert to noise with about twice the usual energy, and an inverted mode does not persist.

## Run

```bash
bash experiments/noise_action_map/droid_inversion/run.sh
```

Offline, on logged frames; needs `frames.npz` of [policy_modes/noise_diversity](../../policy_modes/noise_diversity).

## Question

`noise_diversity` found that pi0.5-DROID often holds two motion modes, but the noise does not tell which one a
sample takes. Run the flow backwards instead: (1) is inversion accurate on the DROID models; (2) do human
demonstrations invert to typical noise, unlike Astra's corrections on pi0-LIBERO (`prompt_steering` B); (3) does the noise inverted
from one mode keep selecting it at the next frame; (4) is the inverse map diagonal in joint space?

## Design

([DESIGN](DESIGN.md); open loop, no robot)
- pi0.5-DROID (chunk 15) and pi0-DROID (chunk 10) on the 184 `noise_diversity` frames of `droid_100`; FlowDAgger inversion.
- Per frame: 32 samples (modes as in `noise_diversity`); invert 8 own samples, the logged human chunk (joint velocity +
  gripper, 15 steps from the dataset) and one representative sample (medoid) of each mode.
- Choice states: the two mode noises, inverted and original, decoded again at the logged frame 8 steps later,
  against 8 random noises there.
- 40 frames: invert edits, either a push on one joint (+0.3 normalized units on every step) or a Cartesian push
  (2 cm over 8 steps, through the arm's Jacobian).
- Typicality is \|z\|²/n over the action block, compared with the model's own samples inverted (the same reference as
  "0.62" in Part 1).
- Sanity: our decoder vs OpenPI's sampler 0.02 / 0.003; action conversion round trip ~1e-7; deterministic; the
  mean first action points along the logged one (cos 0.96 / 0.98).

## Results

| | pi0.5-DROID | pi0-DROID | pi0-LIBERO reference |
|---|---:|---:|---:|
| Round-trip action error: own samples / logged demo (median) | 0.81 % / 1.36 % | 0.49 % / 0.97 % | 1.18 % (`flow_inversion` 1a) |
| \|z\|²/n: own samples inverted | 0.27 | 0.54 | 0.62 |
| \|z\|²/n: logged demo inverted (relative to own, same state) | **0.65** (2.3×) | **1.07** (2.0×) | Astra's corrections 2.9–4.3 (5–7×) |
| Demos inverted within the prior's upper edge / within the own-sample 95th pct | 95 % / 17 % | 62 % / 23 % | |
| Demo distance to the nearest sample / median distance between samples | 0.56 | 0.58 | |
| cos(inverted noise, the noise that produced the sample) | −0.78 | 0.06 | ≈ 0 (`flow_inversion` 1b) |
| States with a real choice | 29 % | 13 % | 11 % (`noise_diversity`) |

Mode noises reused at the next frame (choice states with a next frame: 53 / 24). Gap at t = 2.6 / 2.5 cm.

| | pi0.5-DROID | pi0-DROID |
|---|---:|---:|
| Gap between the two mode noises at t+8, inverted / original (cm) | 1.08 / 1.21 | 0.80 / 0.84 |
| Gap between two random noises at t+8 (cm) | 1.11 | 0.93 |
| Gap beyond the random pairs' 90th percentile, inverted / original | 13 % / 17 % | 8 % / 12 % |
| cos(A−B difference at t+8, at t), inverted / original | 0.86 / 0.88 | 0.90 / 0.90 |

Inverted edits (median over 40 frames; share of the noise edit on the pushed dim, 1/8 = no preference):

| Edit | pi0.5-DROID | pi0-DROID |
|---|---:|---:|
| One joint: share on the pushed noise dim | 0.62–0.82 | 0.67–0.75 |
| One joint: cos(noise edit, action edit) | 0.76–0.87 | 0.74–0.80 |
| Cartesian ±x ±y ±z: cos(noise edit, action edit) | 0.77–0.88 | 0.77–0.84 |
| \|z\|²/n after a one-joint / Cartesian edit (own sample inverted: 0.24 / 0.52) | 0.66–1.31 / 0.61–0.72 | 0.77–1.16 / 1.17–1.40 |

<p><img src="../../../results/noise_action_map/droid_inversion/fig_typicality.png" width="100%" alt="droid_inversion typicality of inverted noise"></p>
<p><img src="../../../results/noise_action_map/droid_inversion/fig_edits.png" width="100%" alt="droid_inversion inverted edits"></p>

## Conclusion

- **Inversion works on the DROID models** and is as accurate as on pi0-LIBERO (0.5–1.4 %).
- **Human demonstrations are close to the models' own distribution**: they invert to about twice the energy of the
  models' own samples. Astra's corrections on LIBERO needed 5–7×. In absolute terms 95 % of pi0.5-DROID's inverted demos
  lie below the prior's upper edge, and each demo sits inside the sample cloud (0.56 of the typical sample distance).
  They are still distinguishable from pi0's own samples (only 17–23 % within their 95th percentile).
- **Inverted noise is not a mode selector across frames.** Decoded again 8 steps later, the two mode noises are as far
  apart as two random noises (ratio 1.03; 13 % beyond the random 90th percentile). Their difference still points the
  same way (cos 0.86), so each noise keeps a consistent push, but the 2.6 cm choice between modes does not carry over.
  The inverted noises do no worse than the noises that produced the modes in the first place, so the inversion is not
  what is lost; the mode is a property of the state.
- **In joint space the inverse is also near-diagonal**: a push on one joint inverts to that joint's noise dim (0.62–0.82,
  more than the linear estimate from the `noise_diversity` Jacobians, 0.58–0.69), and a Cartesian push inverts to a noise edit of
  the same shape as the joint-velocity edit (cos ~0.8). The forward coupling between co-moving joints (shoulder and
  elbow pitch) only spreads part of the edit.
- Together with `noise_diversity`: on DROID models the noise again acts as a per-step push (an action residual in noise
  coordinates), now with more room before it becomes atypical; picking a mode still needs a choice at every step
  (best-of-N, or a learned noise actor), not a reused noise.

## Caveats

Open loop on logged frames; t+8 is the frame the human produced, which may already have committed to one
mode; DROID frames are the models' training data. pi0.5-DROID's inverted noise is anti-aligned with the sampled one
(cos −0.78) and has a quarter of its energy: the 10-step decoder maps many noises to the same chunk and FlowDAgger
returns a different, low-energy preimage. The typical reference is therefore the model's own samples inverted, not
the prior. The gripper is a position command (its push has 8 % round-trip error).

Files: [summary.md](../../../results/noise_action_map/droid_inversion/summary.md), [summary.json](../../../results/noise_action_map/droid_inversion/summary.json). Code:
`experiments/noise_action_map/droid_inversion/` (`data.py`, `rid/droid_backend.py`, `collect.py`, `analyze.py`, `run.sh`).
