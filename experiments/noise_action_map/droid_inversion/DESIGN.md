# `droid_inversion`: flow reversal on pi0.5-DROID: typical noise, mode selection, and diagonality in joint space

**Question.** `noise_diversity`: pi0.5-DROID holds a real choice of motion at 28 % of states, but the noise does not tell which
mode a sample takes, so off-the-shelf noise can only feed best-of-N. The reverse direction is open: invert an action
back to noise. (1) Is inversion accurate on the DROID models? (2) Do human demonstrations (the logged DROID chunk)
invert to **typical** noise, unlike Astra's corrections on pi0-LIBERO (`prompt_steering` B: action block 2.9–4.3 vs 0.62 for pi0's
own chunk)? (3) At choice states, does the noise inverted from one mode **select that mode**, and does it keep
selecting it at the next frame (`prompt_steering` E-style reuse)? (4) Is the inversion of an action edit diagonal in joint space
(noise dim d ≈ joint d), and what does a Cartesian push look like in noise? The linearized answer from the `noise_diversity` Jacobians (rows 0–9) is: forward 0.61 of
the energy on the same dim (pi0-LIBERO 0.86), J Jᵀ ≈ sample covariance (R² 0.69, so the coupling is the joints'
co-motion in the demos), and a regularized inverse of a one-joint push puts 0.58–0.69 on that joint (pi0-LIBERO
0.69–0.74); the exact linear inverse is meaningless (condition number ~8000). Here with the real flow inversion.

## Setup

| Item | Setting |
|---|---|
| Models | pi0.5-DROID (H=15, main) and pi0-DROID (H=10, control); 10 Euler steps; FlowDAgger inversion (reverse-Euler guess + 5 fixed-point refinements per step), as `flow_inversion` / `prompt_steering` |
| States | the 184 `noise_diversity` frames of `droid_100` (46 episodes × 4); next frame = t+8 from the same episode (for reuse) |
| Logged chunk | joint velocity (7) + gripper position (1) from the RLDS `action_dict` for t..t+H−1 (states without a full chunk are skipped for step 2) |
| Units | internal (normalized) actions; displacement in cm via the `noise_diversity` joint-velocity scale + Panda FK; noise typicality as \|z\|²/n over the action block (rows 0..H−1, dims 0–7) and over all 32 dims |

## Steps

| step | what | done when |
|---|---|---|
| S0 | `data.py`: logged H=15 chunks and t+8 observations for the 184 frames | `runs/noise_action_map/droid_inversion/chunks.npz` |
| S1 | `rid/droid_backend.py`: the invertible backend for DROID inputs/outputs; checks: our denoise = OpenPI sampler, determinism, to_internal(to_env(x)) = x | smoke prints the checks |
| S2 | `collect.py` per model, per state: K=32 samples (modes, `noise_diversity` definition); invert 8 own samples + the logged chunk + one medoid per mode; decode the inverted noises (round trip); at choice states decode the inverted and the original mode noises at t+8; on 40 states invert edits (one-joint push ×7, Cartesian push ±x ±y ±z) | `runs/noise_action_map/droid_inversion/<model>.npz` |
| S3 | `analyze.py` | `runs/noise_action_map/droid_inversion/report/summary.md`, figures |

## Metrics

1. **Accuracy**: round-trip action error ‖x' − x‖ / ‖x‖ (executed 8 rows, 8 dims) for own samples and the logged
   chunk; noise recovery cos(z', z) for own samples (`flow_inversion` 1b: ≈ 0 on pi0-LIBERO).
2. **Typicality**: \|z\|²/n of the inverted noise; reference = the model's own samples inverted (the "0.62" of
   LIBERO); prior 1 ± sqrt(2/n). Also: is the logged chunk inside the sample cloud (distance to the nearest of 32
   samples / median sample-to-sample distance)?
3. **Mode selection** (choice states): decode(z_inv(mode A)) lands in mode A (by construction, checks the round trip);
   at t+8, distance between decode(z_A) and decode(z_B) relative to the spread of 8 random noises there, and the
   cosine between the A−B displacement at t and at t+8 (does the noise keep the mode's identity?). Same for the
   original noises that produced the two medoids (inverted vs original).
4. **Edits**: δz = z_inv(base + edit) − z_inv(base). One-joint push (all rows, +0.3 internal units): share of δz energy
   on the pushed dim (diagonality), cos(δz, δa). Cartesian push (2 cm over 8 steps, through the pseudo-inverse of
   the Panda Jacobian): cos(δz, δa), share on the joints the push uses. Typicality of z_inv(base + edit).

## Decision rule

- Logged chunks invert to noise inside the own-sample band and inverted mode noises keep their mode at t+8 more
  than random noises do → inverted noise is a usable **mode selector** on pi0.5-DROID (next: a noise actor trained on
  inverted modes, closed loop in sim).
- Logged chunks invert atypically (like `prompt_steering` B) → demonstrations lie off the sampled distribution even for the data
  the model was trained on; noise steering on DROID models is again an action residual in disguise.

## Caveats

- Open loop on logged frames (no robot, no simulator); t+8 is the logged next frame, not the one the edited action
  would produce.
- DROID frames are training data for both models; that favours typicality of the logged chunk.
- Gripper is a position command (0–1), not a velocity; its push is not comparable with the joints.
- Edits are in internal (normalized) units; the Cartesian push depends on the per-joint velocity scale fitted in
  `noise_diversity` (R² 0.72–0.84).

## Files

```
rid/droid_data.py     S0
rid/droid_backend.py  S1
collect.py            S2 (GPU)
analyze.py            S3 (CPU)
run.sh                pi0.5-DROID -> pi0-DROID -> analyze
```
