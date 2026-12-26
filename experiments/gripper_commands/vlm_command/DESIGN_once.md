# `vlm_command`-once: one VLM call per grasp, through the noise or as a residual

Written 2026-12-21, before any call of this part. Addition to [DESIGN.md](DESIGN.md) (part G); own scripts, own starts, nothing in the main run changes.

**Question**: with a live VLM, does the noise beat the residual when the VLM can be asked **only once** per grasp?

**Why the main run cannot answer this.** Part G stops the simulator while Astra thinks and asks it before every 8-step chunk. A call takes about 5.5 s
(median of the smoke); the whole grasp window is 64 steps = 3.2 s. So a VLM that runs next to the robot can be asked once, not eight times. In the smoke Astra
waited until the hand was about 2.5 cm above the can before it sent a residual `close`. That repeated look is what removes the residual's weak spot
(`scripted_command`: a `close` sent from 10 cm, noise 0.70, residual 0.33). The one-call case is where the noise has its best chance.

**Design** (as part G unless stated)
- One call at step 0. Astra answers `command` (close / open / none) **and `start_step`** (0–63), the step at which the command begins; it then stays in force.
  Same prompt for both channels except the truthful channel paragraph. The delay is what makes the control fair: the residual may wait for the hand to come down.
- The command acts from exactly `start_step` in both channels: residual = gripper action ±1 from that step on; noise = ±0.35 × the grip template on the noise
  rows of that step and later.
- Arms: `pi0` · `noise_now` · `resid_now` (close at step 0, no VLM) · `once_pos_noise` · `once_pos_resid` · `once_img_noise` · `once_img_resid`.
- Starts: **new seeds 110–121** (`scripted_command` used 100–109, the main run 100–107), libero_90 tasks 46 and 58, heights 5 / 10 / 15 cm → 72 starts per arm, 48 of them far (10 / 15 cm).
  Every arm of a start uses the same snapshot and noise stream.

**Primary** (fixed now): far starts, `once_pos_noise` − `once_pos_resid` and `once_img_noise` − `once_img_resid`, Holm-corrected (2 tests).
Secondary: all heights; by task; each arm against `pi0`; the chosen `start_step` and the hand height when the command begins; `noise_now` − `resid_now` (`scripted_command` on new seeds).

**Decision rule**: "noise > residual" if the 95 % interval of the paired difference (bootstrap over task × seed) is above 0 and the Holm-corrected exact McNemar p < 0.05.
"No difference shown" otherwise, "residual > noise" for the mirror case. If the noise beats the residual but not `pi0`, the claim is "forgiving", not "useful".

**Prediction**: `pos`: a tie, because Astra can compute a delay from the height. `img`: noise ahead on the soup can; on the ketchup π0 rarely closes by itself, so the
residual stays ahead there (`scripted_command`: 0.65 vs 0.45).

**Cost**: 288 Astra calls (about 20k tokens each), 504 episodes, estimated 1.5 h after the main run.

**Caveats**: the call sees the start state, before the arm moves, so the latency itself is not simulated; scripted start states; one model, one prompt; two objects.

## Status

- 2026-12-21 16:49: the GPU smoke passed (`runs/gripper_commands/vlm_command/once/smoke_gpu`, seed 150, height 10 cm, one start per task, not part of the main data): first chunks equal across
  the arms, 8 of 8 Astra calls parsed (median 10 s). Astra started the noise command at step 0 in 4 of 4 calls and the residual command at steps 18-22 (2.3 cm above the
  object). So with these starts `once_*_noise` ran exactly like `noise_now`; the smoke is too small (n = 2) to say anything about success.
- 16:49: queued. Nothing in the design or the decision rule was changed after the smoke.
- 17:10: moved in front of the main `vlm_command`. Only the order changed. Interim readings of finished
  blocks may be shown with their n; the decision rule is applied to all 6 blocks (n = 48 far starts).
