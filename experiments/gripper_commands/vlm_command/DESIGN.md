# `vlm_command`: Astra commands only the gripper, or only the speed: through the noise or as a residual

**Question**: a live commander (Astra = `gpt-6.3-astra`, reasoning effort medium, through `codex exec`) gives pi0-LIBERO one
kind of command only. Is the noise channel at least as good as the action residual there?

- **G, gripper (intuitive)**: "close / open / leave it to the policy". The residual sets the gripper action; the noise pushes pi0
  toward its own grasp. `scripted_command` (scripted commands): the residual wins when the close is sent at grasp height (2–5 cm: 0.75–0.88
  vs 0.53–0.68), the noise wins when it is sent from 10 cm (0.70 vs 0.33), because the residual closes in the air. A live
  commander decides *when* to close; does it time the close well enough for the residual, and does it matter what it can see?
- **T, speed (not intuitive)**: "move k times as fast" against a deadline. A speed has no fixed residual: the channel has to read
  pi0's own motion. The residual changes the executed actions; the noise shifts pi0's input so pi0 itself moves faster.

"Noise ≥ residual" means: not worse by more than 10 points (non-inferiority), and "noise > residual" means a paired p < 0.05.

## Commander (both parts)

- Astra sees the policy's two images (front and wrist, 224 px, upscaled 2×) and a text state; it answers JSON
  (`command` or `k`, plus a one-sentence `reason`) through `--output-schema`. Read-only sandbox, ephemeral, no tools.
- **The prompt is the same for both channels except one paragraph that says truthfully what the command does in that channel**
  (as in `unreliable_commander`). So Astra can adapt to the channel, e.g. wait before a residual close.
- A failed call (6 tries) keeps the command in force and is logged.
- Astra is not deterministic; one call per decision, no voting.

## Part G: get the object grasped and lifted, gripper only

- **Start states**: `scripted_command` scenario A builder (scripted P-controller, snapshotted, identical for every arm): gripper open, hand
  above the task object's reference point (body origin) at **2, 5, 10 or 15 cm**, no horizontal offset. libero_90 **46** (soup
  can) and **58** (ketchup). Seeds 100–107 → 2 tasks × 4 heights × 8 = **64 starts per arm** (16 per height).
- **Window**: 64 steps = 8 chunks of 8. **Success** (`scripted_command`'s rule): at step 64 the object is ≥ 3 cm above its start height
  and within 6 cm of the hand.
- **Commander**: asked before every chunk (at most 8 calls); `close` / `open` latch until changed, `none` hands the gripper back to
  the policy. Once the object is lifted ≥ 3 cm and held, Astra is not asked again (the command stays).
- **What Astra sees** (factor 1):
  - `pos`: images + hand position, the object's reference point, hand minus object, gripper state, the last commands and how
    the hand moved;
  - `img`: images + gripper state + the last commands only (what a person watching the cameras knows).
- **Channels** (factor 2):
  - `noise`: noise dim 6 pushed by ±0.35 × the `direction_templates` grip template on every row while the command is in force (`scripted_command`'s
    strength; |z|²/n ≈ 1.2). Nothing else changes.
  - `residual`: the gripper action set to +1 (close) or −1 (open) on every executed step while the command is in force.
- **Arms**: G0 pi0 alone · G1 close at once, noise · G2 close at once, residual (G1, G2 = `scripted_command`'s arms, no commander) ·
  G3 Astra `pos` + noise · G4 Astra `pos` + residual · G5 Astra `img` + noise · G6 Astra `img` + residual.
- Same noise stream per start for every arm (rng from task, seed, height); same snapshot.
- **Primary**: G3 vs G4 and G5 vs G6, pooled over the 64 starts. **Secondary**: by height (2–5 vs 10–15 cm) and task; Astra vs
  "close at once"; height of the hand above the object when Astra first said `close`; closes on nothing.
- **Prediction**: with `pos`, the residual ≥ noise at 2–5 cm and both near "close at once"; at 10–15 cm and with `img`, the
  noise ≥ residual, because a mistimed close costs the residual the grasp and costs the noise nothing.

## Part T: finish before a deadline, speed only

- **Task**: LIBERO-Object #0, "pick up the alphabet soup and place it in the basket" (seen: pi0 does it alone, so the
  bottleneck is time, not skill). Official start states, seeds 100–129 → **30 starts per arm**.
- **Deadline D**: 0.6 × pi0 alone's median steps to success on the calibration starts 150–159 (smoke, not reused), rounded down
  to the nearest multiple of 8. The episode ends at D. **Success** = LIBERO's success check by step D.
- **Commander**: asked every 16 steps (2 chunks), returns a speed factor **k ∈ [0.5, 3]** (1 = the policy's own speed).
  State: instruction, step t of D, hand / soup can / basket positions, gripper state, k in force, how far the hand moved in
  the last 16 steps, pi0's own planned motion for the next 8 steps, objects moved since the start.
- **Channels**, all from the same fresh chunk of pi0 at every 8 steps; v̄ = pi0's mean translation action over the 8
  executed rows (env units):
  - `noise`: the `vlm_planner` mapper's **open-loop** push for the per-step offset u = (k − 1) v̄ (no solve: pi0 decides how much of
    the push it turns into motion; the commander sees the measured speed and can ask for more).
  - `offset` (residual): the same u added to every executed action (translation dims), as `vlm_planner`'s `direct` arm.
  - `scaled` (residual): each executed step's translation multiplied by k (the best action-space speed knob: it keeps pi0's
    within-chunk profile).
  - Rotation and gripper are pi0's own in every arm. Actions are clipped to [−1, 1].
- **Arms**: T0 pi0 alone · T1 / T2 / T3 fixed k = 2 through noise / offset / scaled (no commander) · T4 Astra + noise ·
  T5 Astra + offset · T6 Astra + scaled.
- Same noise stream per start for every arm.
- **Primary**: T4 vs T5 (same command, same offset, different channel). **Secondary**: T4 vs T6; Astra vs fixed k = 2; vs pi0;
  steps to success, the measured speed ratio (hand path over 8 steps / pi0's own on the same start, first chunk), dropped
  object, other objects moved > 3 cm, the k Astra chose by phase.
- **Prediction**: honestly unclear. Noise ≈ a diagonal residual (Finding 0) predicts T4 ≈ T5; `scaled` may beat both.
  Noise > residual would need pi0 to use the push less where it is precise (grasp, place).

## Sanity checks in the output

Determinism (the same z twice → the same chunk, max |Δa|), |z|²/n per chunk, the first chunk identical across arms of one start,
Astra latency / tokens / failed calls / unparsable replies, open-loop mapper ratio (measured offset / asked) for T.

## Steps

1. **Smoke** (`runs/gripper_commands/vlm_command/smoke`), done when every arm ran without error and the checks are written:
   G: task 46, seed 150, heights 2 and 15, all 7 arms. T: pi0 alone on seeds 150–159 (sets D), then seed 160 for every arm.
2. **Full**: G then T, each start running all its arms before the next start (seed-major), resumable.
3. **Analyze** (CPU) → `runs/gripper_commands/vlm_command/report/summary.md` + figures; export to `results/gripper_commands/vlm_command/every_chunk/`; README section.

Decision rule (fixed now): per primary pair, "noise ≥ residual" if the paired 95 % bootstrap interval of (noise − residual)
has its lower end above −0.10; "noise > residual" if also exact McNemar p < 0.05. Anything else is reported as "residual better"
or "no clear difference".

## Cost

About 330 Astra episodes, ≈ 2,300 calls (median 7 s per call for `gpt-6-astra` in `vlm_planner`; 6.3 may be slower), ≈ 8 h with the
simulator. Shares the VLM usage limit with `vlm_planner`'s four-task run. The smoke cuts in once
between two `vlm_planner` runs; the full run waits for the GPU.

## Caveats

- G starts are scripted (pi0 did not drive there), as in `scripted_command`; G is about the grasp moment, not the whole task.
- One noise strength for the gripper, one mapper calibration (`direction_templates` probe) for the speed.
- The commander knows the channel; a channel-blind prompt is not run.
- T uses one seen task; its deadline is set from pi0's own times on 10 starts.
- Simulator time stops while Astra thinks (no latency effect).

## Amendment 1 (2026-12-20, after the smoke, before any main data)

The smoke (`runs/gripper_commands/vlm_command/smoke/report/summary.md`) passed every technical check (determinism 0.0, all 14 arms ran, Astra about
6 s per call), but the speed deadline was unusable: pi0 alone needs 128–200 steps (median 144) on the calibration starts, so
0.6 × 144 = 88 steps, and at 88 steps no arm finished, not even fixed k = 2 in any channel. Reasons seen in the smoke:
pi0 already moves near the action limit while carrying (the residual's delivered offset is 0.3–1.0 of the asked one because
actions clip at ±1), so k = 2 gives only about 1.3× the path per chunk; grasping and releasing take a fixed time.

New rule, fixed before the main run: the fixed k = 2 arms (noise / offset / scaled) are also run without a deadline on the
calibration starts 150–159 (`run.sh calib2`); **D = the multiple of 8 nearest to the midpoint between pi0 alone's median steps
and the fastest fixed arm's median** (failures count as 400). Written to `runs/gripper_commands/vlm_command/deadline.json` with how many calibration
episodes of each arm finish within D.

Also seen: the open-loop mapper push at k = 2 gives |z|²/n (dims 0–6) ≈ 4.4; `vlm_planner`'s solved mapper (Astra +
mapper) is at a similar level (median noise rms 2.0, so |z|²/n ≈ 5). Kept, for consistency with `vlm_planner`, and reported.

Result of the calibration (`runs/gripper_commands/vlm_command/smoke/calib2`, `runs/gripper_commands/vlm_command/deadline.json`): **D = 136 steps**. Medians (failures as 400):
pi0 144, fixed k = 2 scaled 132, offset 160, noise 184. A fixed k = 2 fails on 1–3 of the 10 starts in every channel (the hand
overshoots and circles until step 400). Finished within 136: pi0 2/10, noise 4/10, offset 4/10, scaled 5/10.

## Amendment 2 (2026-12-21, before any main data): part T is dropped

Part G is unchanged (8 seeds, 64 starts per arm, same arms, tests and decision rule); the main run is G only, 448 episodes instead of 658.
`run.sh full speed` would still run the original plan.

- Reason: the calibration gave no sign that a speed command favours the noise (finished within 136 steps, 10 starts: noise 4, offset 4, scaled 5, pi0 2). pi0 already
  moves near the action limit, so every channel saturates, and 30 starts could not have shown a small difference.
- **Consequence for claims**: speed is *not tested*, neither for nor against the noise. The 10 calibration starts also set the deadline, so they are a pilot only.
- Added instead: one Astra call per grasp ([DESIGN_once.md](DESIGN_once.md)), run after G on new seeds.
