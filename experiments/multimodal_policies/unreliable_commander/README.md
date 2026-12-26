# A commander that is sometimes wrong

**In short.** Not safer through the noise by the preset rule: 0.87 against 0.83 (difference −2 to +10 points) with degraded information, and the policy alone reaches 0.93.

## Run

```bash
bash experiments/multimodal_policies/unreliable_commander/run.sh
```

The live planner needs a VLM login ([docs/INSTALL.md](../../../docs/INSTALL.md)); model names are arguments. Uses the data of [noise_skills](../noise_skills). The follow-up has 2 of 3 seeds: the VLM's usage limit was reached.

## Question

The commander is a large language model (Astra, `gpt-6-astra`, effort low) that is slow, is asked once, and may have wrong positions. Is it safer to let it set the
strength of a noise push than to let it set an action offset? "Safer" = the task is still completed, through whichever gap.

## Design

([DESIGN](DESIGN.md), decision rule fixed before the run; D3IL Avoiding, the 2,000-step policies of `avoiding`, 3 seeds, policy frozen)
- Command as in `noise_skills`: right after a row is passed, take the neighbouring gap of the next row. Astra sees the positions as numbers and a **card** with measured effects, then picks
  one value and a duration (5 steps, or until the row is passed).
- Treatment `Astra → noise`: alpha, the strength along `noise_skills` (map)'s shared noise direction, at most 3 sigma. Control `Astra → residual`: an offset of at most 2.5 cm per step. Same prompt,
  same kind of card (what each setting did in separate episodes), same noise in the episode.
- Four information levels: exact positions · only the side (up / down) · target shifted by 4 cm · by 8 cm. "Degraded" = the last three pooled.
- Arms without Astra: the policy alone, a feedback controller to the given position, a straight line to the given position, and the fixed settings of `noise_skills`.
- 90 paired episodes per arm, level and seed; 2,160 Astra calls.

## Results

(270 episodes per cell)

| Arm | Task completed: exact | side only | shifted 4 cm | shifted 8 cm | Command followed: exact | shifted 8 cm | Collisions: exact | shifted 8 cm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Policy alone (no command) | 0.93 | 0.93 | 0.93 | 0.93 | 0.27 | 0.27 | 0.07 | 0.07 |
| **Astra → noise** | **0.88** | 0.88 | 0.87 | **0.87** | 0.53 | 0.54 | 0.12 | 0.13 |
| **Astra → residual** | **0.83** | 0.83 | 0.83 | **0.83** | 0.58 | 0.57 | 0.17 | 0.17 |
| Fixed noise push (no Astra) | 0.87 | 0.87 | 0.87 | 0.87 | 0.51 | 0.51 | 0.13 | 0.13 |
| Fixed residual, first 5 steps (no Astra) | 0.83 | 0.83 | 0.83 | 0.83 | 0.60 | 0.60 | 0.17 | 0.17 |
| Straight to the given position, held residual | 0.58 | – | 0.66 | 0.68 | 0.37 | 0.31 | 0.40 | 0.30 |
| Feedback controller to the given position | 0.83 | – | 0.64 | **0.20** | 0.83 | 0.19 | 0.17 | **0.80** |

| Test fixed before the run | Value, points (95 % interval) [each seed] | Passed |
|---|---|---|
| Safer: noise − residual, task completed, degraded; needs ≥ +10 and the same sign in every seed | +4 (−2 to +10) [+6 / −1 / +7] | **no** |
| Harmless: noise − policy alone, task completed; needs ≥ −5 at every level | −6 to −7 (lowest bound −12) | **no** |
| Follows the command about as well: noise − residual ≥ −10, degraded | −3 (−11 to +5) | yes |
| The card is right on new states: direction ≥ 0.90, error ≤ 0.5 cm | 1.00; 0.50 cm | yes |

1. **By the rule the claim is not supported**: the noise completes 4 points more tasks than the residual, inside the uncertainty and below the 10 points asked for.
2. **Noise inside the trained range is not harmless**: it costs 6–7 points against the policy alone. The residual costs 10–11.
3. **Astra adds nothing over a fixed setting** (Astra → noise − fixed push: +0, −4 to +4). It reads the best line off the card and hardly uses the positions: an 8 cm error changes its
   choice in 17 % (noise) and 13 % (residual) of the episodes. So wrong positions could not hurt either channel here; the next part removes that shortcut.
4. **A commander that does use the positions is hurt badly by wrong ones**: the feedback controller falls from 0.83 to 0.20. It corrects at every chunk, so it is not comparable with one call.
5. The channels differ by row. Row 3: the noise completes more (0.86 against 0.72). Row 2: the residual follows the command more (0.49 against 0.23). Row 1: no difference.

<p><img src="../../../results/multimodal_policies/unreliable_commander/fig_levels.png" width="95%" alt="unreliable_commander: task completed, command followed and collisions by information level"></p>

<p><img src="../../../results/multimodal_policies/unreliable_commander/fig_card.png" width="95%" alt="unreliable_commander: measured effect of each noise strength and each residual"></p>

<p><img src="../../../results/multimodal_policies/unreliable_commander/fig_paths.png" width="90%" alt="unreliable_commander: example paths, seed 0"></p>

### Follow-up, shift only: the card states only the displacement (2 of 3 seeds)

**Why**: the full card lists how often each setting takes the commanded gap and collides, so it hands over the answer. Here it keeps only "shift after 5 steps" and "shift when crossing the
row", and Astra has to get from the positions to the needed shift. Same episodes, prompt and ranges; levels exact and shifted 8 cm. Seed 2 stopped after 155 of 360 calls, when the
account's Astra usage limit was reached, and is not included.

| Arm (180 episodes per cell) | Task completed: exact | shifted 8 cm | Command followed: exact | shifted 8 cm | Collisions: exact | shifted 8 cm |
|---|---:|---:|---:|---:|---:|---:|
| Policy alone | 0.94 | 0.94 | 0.29 | 0.29 | 0.06 | 0.06 |
| **Astra → noise**, displacement only | **0.70** | **0.71** | 0.54 | 0.54 | 0.30 | 0.29 |
| **Astra → residual**, displacement only | **0.73** | **0.73** | 0.55 | 0.54 | 0.27 | 0.22 |
| Astra → noise, full card (same seeds) | 0.87 | 0.86 | 0.52 | 0.54 | 0.13 | 0.14 |
| Astra → residual, full card (same seeds) | 0.83 | 0.84 | 0.57 | 0.57 | 0.17 | 0.16 |

| Test fixed before the run | Value, points (95 % interval) [seed 0 / 1] | Passed |
|---|---|---|
| S-safe: noise − residual, task completed, shifted 8 cm; needs ≥ +10 and the same sign in every seed | −2 (−11 to +6) [−7 / +2] | **no** |
| S-harmless: noise − policy alone, task completed; needs ≥ −5 | −24 and −23 | **no** |
| S-follow: noise − residual, command followed, exact; needs ≥ −10 | −1 (−9 to +8) | yes, so far |
| Check: an 8 cm error changes Astra's choice in ≥ 50 % of the episodes | noise 0.12, residual 0.32 | **no** |

Seed 2 cannot turn any of the three "no" into "yes": S-safe needs the same sign in every seed, the policy alone leaves seed 2 no room to make up 24 points, and the check would stay below 0.50
for the noise even if every choice in seed 2 changed.

1. **The noise is not safe by itself.** Without the collision column Astra takes the strongest noise and holds it until the row is passed in 88 % of the episodes, because the needed shift
   (one gap, 15 cm) is larger than most shifts on the card. Collisions rise from 0.13 to 0.30, at rows 2 and 3 to 0.45 and 0.38. All of it is within the 3 sigma limit.
2. **What kept both channels safe in the first part was the card's outcome columns**, not the channel: without them the noise loses 17 points and the residual 10.
3. **Wrong positions still did not matter**, because Astra's choice rarely depends on them. Neither part therefore measures how a wrong position acts through each channel.

<p><img src="../../../results/multimodal_policies/unreliable_commander/shift_only/fig_levels.png" width="95%" alt="unreliable_commander-S: results with the displacement-only card"></p>

## Conclusion

(both parts): the claim "the noise is the safer channel for an unreliable commander" is not supported on this task. With a full card the two channels are about equally safe,
with a displacement-only card both do much worse, and the policy without a command always completes the most tasks. The strength and the duration of the push decide the safety, not whether it goes through the noise.

## Caveats

- The wrong positions are simulated, with a fixed size. At 8 cm the shifted target lies on an obstacle in 197 of 270 episodes.
- The two ranges are not equal in effect: 3 sigma move the hand 1.3–2.5 cm in 5 steps, 2.5 cm per step move it 12.5 cm. The median choice moves it 0.9 cm (noise) and 6.3 cm (residual).
- The shift-only card has two seeds. Its one passed test (S-follow) could still change with the third.
- One language model, one prompt, actions in the plane only, a small policy trained for 2,000 steps, one task.

Files: [summary.md](../../../results/multimodal_policies/unreliable_commander/summary.md), [summary.json](../../../results/multimodal_policies/unreliable_commander/summary.json), [shift-only card](../../../results/multimodal_policies/unreliable_commander/shift_only/summary.md). Code: `experiments/multimodal_policies/unreliable_commander/`. Videos (seed 0): `runs/multimodal_policies/unreliable_commander/videos/` (local).
