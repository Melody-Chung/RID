# `avoiding_pi05`: noise multimodality on a benchmark that has it — pi0.5 fine-tuned on D3IL Avoiding

## Question
LIBERO showed no real multimodality (task 8 demos 50/50 the same pot order; pi0 at one fixed start 32/32 the same
pot; gripper "modes" are switch timing, R6). D3IL Avoiding is built for it: one fixed start, 24 routes around 6
obstacles in the human demos. Does a pi0.5 fine-tuned there spread over routes with the noise, at the same state, and
can the route be read from / steered by the noise?

## Setup
- Model: pi0.5 fine-tuned on visual D3IL Avoiding by a third party, `yunfeixie/best-k-policy-checkpoints`,
  `E008/pi05/avoiding/e008_pi05_avoiding_best-of-1_seed-0/step-007999` (K = 1 = ordinary flow matching, 8,000
  updates). Only `params/` and `assets/` downloaded (12.4 GB, sha256-verified) to
  `.local/models/d3il/pi05_avoiding_bo1_s0_step7999`.
- Simulator: D3IL (`.local/d3il`, github ALRhub/d3il), conda env `d3il` (python 3.10, MuJoCo 2.3.2, gym 0.21, numpy
  1.26, pin 2.7, pybullet); worker `sim_worker.py`, scene camera `bp_cam` rendered at 224 x 224.
- Known from the checkpoint: state = [desired xy, current xy] (4), action = increment of the desired xy (2), quantile
  normalisation. Start pose (0.525, -0.280) equals the state's q01 — consistent.
- **Not known** (training config not published): prompt, discrete state tokens or not, action horizon, wrist slot.

## Steps
1. Smoke / config sweep (done when one variant reaches a clear success rate): 5 episodes each for a few variants
   (discrete state on / off, horizon 10 / 50, prompt). If none succeeds, the guessed input format is wrong; stop.
2. Fixed start x 50 noise seeds with the working variant: success, route distribution (D3IL's 9-bit mode code),
   route entropy (D3IL's normalised entropy, log base 24) vs the demos' 24 routes.
3. If routes spread: open-loop decode at the start (and at each obstacle level) over many noises, check whether the
   route is decided by the noise and which noise directions separate routes (as in `mode_commitment` for pi0.5-DROID).

## Caveats
- Third-party checkpoint; a wrong input format shows up as low success, not as an error.
- GPU is shared: runs only when no other GPU job (`subtask_order`) is active.
