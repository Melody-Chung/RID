# Making pi0 grasp another object: moved noise centre, FRS and DSRL

**In short.** Moving the noise centre toward the target is what works. With direction commands the mapper alone lifts the named object in **27 of 30** episodes and the paper's FRS in 26; plain DSRL reaches 12, and DSRL on top of either centre adds nothing (25 and 25). When pi0 finishes the task after the lift, the object ends in the basket in 22 (mapper), 20 (residual) and 19 (FRS) of 30; with our steering kept on it is 13, 13 and 19.

## Run

```bash
bash experiments/mapper_vs_frs/retarget_rl/run_positions.sh       # target position known, DSRL around a moved centre, transfer to other tasks
bash experiments/mapper_vs_frs/retarget_rl/run_directions.sh      # direction commands only: FRS and mapper, alone and with DSRL; placement
```

`run_positions.sh` takes several GPU hours per DSRL arm (800 training episodes).

## Question

In a new scene, telling a VLA what to grasp does not work (`prompt_steering`, `grasp_words`, `noun_routing`). Suppose a strong
vision-language model points at the object instead. Can pi0 then be steered there through its noise, and does
reinforcement learning in the noise help? DSRL (RL that picks the noise) keeps the noise near pi0's own sample, within
±1 per element. That cannot reach a target this far off pi0's own path (pi0 alone closes its gripper a median 29 cm
from it), since 4 cm of hand motion already needs 7–9 sigma for pi0 (`variance_share`). The idea tested here is to **move the
noise centre first** when the push needed is beyond that range, and then let DSRL work around the new centre.
- The centre comes from the `vlm_planner` mapper.
- The FRS add-on (2026-12-20, FRS + DSRL) makes the centre with flow reversal instead
  (FRS, arXiv 2606.13675): write the chunk you want, then invert it to noise with 10-step reverse Euler.

## Design

([DESIGN](DESIGN.md), "Step 1"; pi0-LIBERO, closed loop)
- **Task**: libero_90 task 46. pi0 is told "pick up the alphabet soup and put it in the basket".
  - The target is one of the other objects: cream cheese, ketchup or tomato sauce, at its start x/y. The simulator's
    true position stands in for the vision-language model.
  - Success = the named object lifted more than 3 cm. pi0 alone never does this (0/30).
- **Controller** (the same in every arm), once per 8-step chunk:
  - The wish u = target − hand − pi0's own predicted motion, on x/y only, in action units, clipped to ±1.
  - Steering stops at pi0's first gripper close (the chunk is cut there). pi0 then runs alone for up to 64 steps.
- **Arms**. a = the SAC actor's output in [−1, 1]⁷, added to noise dims 0–6 on every chunk row. "Out of range" = the
  mapper's push for u exceeds 1 on some element, which happened in 86–90 % of the steering chunks. The mapper and FRS
  arms share this gate and the actor's inputs, so they differ only in how the centre is made.

| Arm | Executed in a chunk that is out of range (otherwise: pi0's noise z0, plus a in the DSRL arms) | RL |
|---|---|---|
| pi0 alone | z0 | – |
| mapper centre | z0 + the mapper's push for u | no |
| FRS centre | z_FRS = pi0's chunk with u added on x/y, inverted to noise (padding dims from z0) | no |
| residual, no RL (`hybrid_gripper`) | pi0's chunk with u added on x/y | no |
| plain DSRL | z0 + a (no centre) | SAC |
| mapper centre + DSRL | z0 + mapper push + a | SAC |
| FRS centre + DSRL | z_FRS + a | SAC |
| residual RL | pi0's chunk + u + 0.13 · a (action units; 0.13 ≈ the actor's noise range ±1 converted to actions) | SAC |

- **SAC**:
  - 800 training episodes on initial states 100–129, one RL seed (0).
  - Reward: progress toward the target per chunk, plus 10 for lifting it.
- **Evaluation**: every 200 training episodes, on initial states 140–149 × 3 targets = 30 episodes, with the
  deterministic actor. Every arm sees the same noise streams, so the arms are paired episode by episode.
  - The no-RL residual comes from `hybrid_gripper`'s run, on the same 30 episodes and noise streams.
  - That run also re-ran the mapper centre and mapper centre + DSRL, and got the same 23/30 and 25/30.
- **Sanity**:
  - Same noise twice: difference 0.
  - FRS round trip of pi0's own chunk: error 0.010, against 0.043 between two noises.
  - An asked 0.5-unit x/y offset: FRS delivers 0.68 of it (`flow_inversion`: 0.656). The mapper's open-loop push delivers 1.45.
  - Noise \|z\|²/n: FRS 1.11, mapper 3.13. Ordinary noise is 1; pi0's own chunk inverted is 0.34 at this state.

## Results

(final evaluation, 30 episodes per arm; typicality = median over episodes of \|z\|²/n on the 7 action dims, ordinary noise 1)

| Arm | RL | Named object lifted (95 % CI) | Ketchup | Median close error (cm) | Typicality |
|---|---|---|---:|---:|---:|
| pi0 alone | – | 0/30 (0.00–0.11) | 0/10 | 29.1 | 1.01 |
| mapper centre | no | 23/30 (0.59–0.88) | 3/10 | 0.9 | 5.79 |
| **FRS centre** | no | **27/30** (0.74–0.97) | 7/10 | 1.5 | 1.90 |
| **residual, no RL** (`hybrid_gripper`) | no | **27/30** (0.74–0.97) | 7/10 | 0.6 | 1 (pi0's own noise) |
| plain DSRL | SAC | 2/30 (0.02–0.21) | 0/10 | 22.5 | 1.23 |
| mapper centre + DSRL | SAC | 25/30 (0.66–0.93) | 5/10 | 1.0 | 4.50 |
| FRS centre + DSRL | SAC | 22/30 (0.56–0.86) | 5/10 | 1.7 | 2.05 |
| residual RL | SAC | 19/30 (0.46–0.78) | 1/10 | 2.0 | 1.02 |

Cream cheese and tomato sauce are 10/10 for every arm with a centre or a residual and without RL, and for mapper centre + DSRL.
Two RL arms lose some of them (FRS + DSRL: tomato sauce 7/10; residual RL: tomato sauce 8/10).

Evaluation over training (named object lifted, 30 episodes per point; some points were taken one episode late):

| Arm | ep 0 | 200 | 400 | 600 | 800 |
|---|---:|---:|---:|---:|---:|
| plain DSRL | 0.10 | 0.10 | 0.17 | 0.07 | 0.07 |
| mapper centre + DSRL | 0.80 | 0.70 | 0.73 | 0.80 | 0.83 |
| FRS centre + DSRL | **0.90** | 0.50 | 0.57 | 0.73 | 0.73 |
| residual RL | 0.73 | 0.63 | 0.37 | 0.13 | 0.63 |

Paired on the same 30 episodes (successes of A only · of B only, exact McNemar test):

| A vs B | A only · B only | p |
|---|---:|---:|
| FRS centre vs mapper centre | 5 · 1 | 0.22 |
| FRS centre vs residual, no RL | 1 · 1 | 1.00 |
| FRS centre + DSRL vs FRS centre | 0 · 5 | 0.06 |
| FRS centre + DSRL vs mapper centre + DSRL | 1 · 4 | 0.38 |
| FRS centre + DSRL vs plain DSRL | 21 · 1 | < 0.001 |
| mapper centre + DSRL vs residual, no RL | 1 · 3 | 0.63 |
| mapper centre + DSRL vs residual RL | 6 · 0 | 0.03 |
| residual RL vs residual, no RL | 0 · 8 | 0.008 |

- **Moving the centre is what makes the target reachable.** Plain DSRL stays at 2/30 after 800 episodes, and every arm
  with a centre reaches 22–27/30.
- **FRS makes a better centre than the mapper, and exactly as good as the residual it is built from.**
  - FRS centre 27/30 against mapper centre 23/30 (5 · 1, p = 0.22), with noise much closer to ordinary (1.9 against 5.8).
    The difference is in the ketchup (7/10 against 3/10).
  - FRS's centre is the controller's residual chunk passed back through pi0. It delivers only 0.68 of the offset per
    chunk, but re-planning every 8 steps makes up the rest, and it ties the plain residual episode for episode (1 · 1).
- **RL on top of the FRS centre makes it worse.**
  - FRS centre + DSRL starts at 27/30 (episode 0 = the untrained actor, which acts almost like the FRS centre alone),
    drops to 15/30 at episode 200 and ends at 22/30. That is 0 · 5 against the FRS centre without RL (p = 0.06).
  - Mapper centre + DSRL stayed between 21 and 25 of 30 (24 at episode 0, 25 at the end). Residual RL had the same kind of
    dip as FRS (0.73 → 0.13 → 0.63) and ends 8 episodes below the residual without RL (p = 0.008).
  - With one RL seed per arm, the depth of these dips is not reliable. But no RL arm ends more than one episode above its
    own episode-0 evaluation.

### The paper's FRS, with direction commands only

(2026-12-21) ([design and result](DESIGN_direction_commands.md),
[summary.json](../../../results/mapper_vs_frs/retarget_rl/direction_commands_frs/summary.json)). "FRS centre" above uses only the paper's inversion step; its displacement comes from our controller, which knows
the distance. The paper gives a sign per axis. Here all three arms get exactly the same signs (`frs_vs_residual`'s commander) on the same 30 episodes, no RL:

| Arm (the same direction commands) | Named object lifted | Cream cheese · ketchup · tomato sauce | Share of the commanded motion delivered | Typicality |
|---|---|---|---:|---:|
| paper's FRS | **26/30** | 10 · 9 · 7 | 0.38 | 1.9 |
| mapper push (open loop) | 18/30 | 10 · 0 · 8 | 1.39 | 9.0 |
| residual (translation replaced) | 23/30 | 10 · 3 · 10 | 1.00 | 1.0 |

Paired: mapper vs FRS 3 · 11 (p = 0.06), residual vs FRS 3 · 6 (p = 0.51), mapper vs residual 0 · 5 (p = 0.06).

- **Our mapper does not match the paper's FRS here**; it did in `frs_vs_residual` (0.43 against 0.35, p = 0.10). Neither difference is significant and they point in opposite directions.
- FRS's lead over the mapper is all ketchup (9 · 0; on the other two objects the mapper leads 3 · 2). On ketchup the mapper's push overshoots (1.56 × the command) with
  noise very far from ordinary (12.8), and the gripper closed at step 17–24 in 8 of 10 episodes, 4–8 cm beside the bottle.
- Not the same mapper setting as in `frs_vs_residual`: there the push was solved per chunk to FRS's strength (0.53 × the command). Here it is step 1's open-loop push at full strength.
  The strength-matched mapper is in the next part.
- n = 30, one task, an oracle commander. The paper's DSRL stage was not run.

### The paper's FRS against the mapper, each alone and with DSRL

(2026-12-24) ([design, written before the run](DESIGN_direction_commands.md),
[summary.md](../../../results/mapper_vs_frs/retarget_rl/direction_commands/summary.md)). Every arm gets the same direction commands on the same 30 episodes. The mapper is the one of `frs_vs_residual`: its push is solved per chunk to FRS's strength (0.53 × the command).
DSRL: 800 training episodes, one RL seed, last evaluation.

| Arm | Named object lifted (95 % CI) | Cream cheese · ketchup · tomato sauce | Evaluations at 0 / 200 / 400 / 600 / 800 episodes |
|---|---|---|---|
| pi0 alone | 3/30 (0.03–0.26) | 0 · 0 · 3 | – |
| plain DSRL | 12/30 (0.25–0.58) | 0 · 5 · 7 | 8 / 5 / 5 / 10 / 12 |
| paper's FRS | 26/30 (0.70–0.95) | 10 · 9 · 7 | – |
| paper's FRS + DSRL | 25/30 (0.66–0.93) | 10 · 8 · 7 | 27 / 14 / 20 / 25 / 25 |
| mapper | **27/30** (0.74–0.97) | 10 · 8 · 9 | – |
| mapper + DSRL | 25/30 (0.66–0.93) | 9 · 6 · 10 | 26 / 25 / 24 / 22 / 25 |
| residual, no RL (run of 2026-12-21, same commands and starts) | 23/30 (0.59–0.88) | 10 · 3 · 10 | – |

- **Primary: no difference shown** between mapper + DSRL and FRS + DSRL (25 against 25; 4 · 4, p = 1). Without RL neither (27 against 26; 3 · 2, p = 1).
- **At FRS's strength the mapper keeps up with FRS.** The open-loop full-strength push above reached 18/30; solved per chunk it reaches 27/30 (10 · 1, p = 0.01), with less extreme noise (typicality 2.8 against 9.0).
- **DSRL adds nothing to either centre** (−1 and −2 episodes, p = 1 and 0.73). FRS + DSRL dips to 14/30 at 200 episodes, as in step 1; mapper + DSRL stays between 22 and 26.
- **The centre still beats plain DSRL** (25 against 12: p = 0.007 for FRS, 0.002 for the mapper). Plain DSRL does better here than in step 1 (12/30 against 2/30), where steering stopped at the first gripper close, and it was
  still rising at the end, so 800 episodes may not be its limit.
- **The plain residual is not clearly worse**: 23/30, against the mapper 2 · 6 (p = 0.29), against FRS 3 · 6 (p = 0.51). This comparison was not in the plan.
- Checks: same noise twice, difference 0; the FRS arm repeats the 30 episodes of 2026-12-21 exactly (same success, same length). n = 30 shows only differences of about 8 episodes or more.

#### Why DSRL adds nothing here

(analysis of 2026-12-25, from the evaluation episodes above and a check on their first chunks)
- **There is little room.** The centres alone fail 4 (FRS) and 3 (mapper) of the 30 episodes. DSRL fixed 2 and 3 of those, and broke 3 and 5 others.
  A loss of 1–2 episodes is within the noise of one RL seed and 30 episodes.
- **RL learned to be faster, not to succeed more often.** Successful episodes end sooner: FRS + DSRL needs a median of 48 steps against 64 for FRS alone
  (faster in 15 of the 23 episodes both solve, slower in 8, p = 0.21). Mapper + DSRL needs 56 against 64 (16 · 6, p = 0.05).
  The reward pays for each chunk's reduction of the horizontal distance and discounts the lift bonus (γ = 0.97). With 26–27 of 30 already solved, speed is most of what is left to learn.
- **For the mapper, speed costs precision on the ketchup bottle.** Mapper + DSRL loses 4 ketchup episodes and 1 cream cheese episode, and gains 3.
  In the 4 lost ketchup episodes it reaches the point above the bottle earlier (step 24–32; the mapper alone, step 56–64 in three of them).
  In three of the four it then closes 4.5–5.5 cm from the bottle; the mapper alone closed 0.7–2.0 cm from it in the same episodes.
  The median close error of mapper + DSRL's failures is 2.3 cm at episode 0 and 4.5 cm at episode 800.
- **For FRS, the actor closes the gripper at the start.** At the last evaluation, FRS + DSRL closes the gripper within the first 8 steps in 10 of 30 episodes.
  FRS alone, both mapper arms and plain DSRL do this in no episode, at any evaluation. Eight of the ten still lift the object later.
  The other two do not: ketchup at initial states 144 and 146, closed at step 1, nothing lifted in 304 steps. They are two of FRS + DSRL's three losses.
  The cause is in the paper's reference, as a check on the first chunk of the 30 evaluation episodes shows
  (`gripper_check.py`, [summary.json](../../../results/mapper_vs_frs/retarget_rl/gripper_check/summary.json), with the same noise and commands as the evaluation):

  | First chunk from | Gripper action, first 8 steps (−1 = open) | Noise on the gripper dim | Push on that dim that closes the gripper (median) | Closed by a push within ±1 (the actor's range) | Closed by a random actor action |
  |---|---:|---:|---:|---:|---:|
  | pi0's own noise | −0.99 | −0.03 | +2.0 | 1/30 | 0.4 % |
  | paper's FRS | −0.97 | **+1.54** | **+0.75** | **30/30** | **17.5 %** |
  | mapper | −1.00 | −0.03 | +2.0 | 0/30 | 0 % |

  - The paper's reference holds the gripper at 0 (halfway), while pi0 holds it open (−1).
    Inverting that reference puts the gripper's noise at +1.5, about three quarters of the way to where pi0 starts to close (near +2).
    The decoded gripper is still open, so FRS alone never closes early. But the actor's range of ±1 reaches the edge in every episode.
    The mapper pushes only the translation dims and leaves the gripper's noise where pi0 drew it.
  - The trained FRS actor puts +0.51 to +0.76 on that dim in 10 episodes, and −0.71 to −0.20 in the other 20.
    Those 10 are exactly the evaluation's 10 early closes.
    Random actions close 17.5 % of these chunks. This fits the 5–35 % of FRS + DSRL training episodes (per block of 100) that closed early. The mapper + DSRL figure is 0–1 %.

### The object into the basket

(2026-12-26; [design, written before the run, with two amendments](DESIGN_direction_commands.md), [summary.md](../../../results/mapper_vs_frs/retarget_rl/placement/summary.md)).
The lift-only success above does not say whether the steered grasp is useful for the task, so the trained actors (800 episodes, no new training) and the arms without RL were evaluated again on the same 30 episodes.
- Until the named object is lifted, each episode is the same as in the evaluation above. After the lift the episode goes on, up to LIBERO's limit of 400 steps.
- Success = LIBERO's own `In(object, basket)`, the check it uses for the soup in this task.
- **Steered** (the planned main arms): after the lift the commander points 16 cm above the basket, as in the container phase of `frs_vs_residual`, and goes quiet on arrival.
  If the object is lost it points back to the object.
- **Handoff**: nothing after the lift. The actor and the centre are off, so pi0 alone carries and releases. For the two DSRL centres and scaled residual 0.53 this was added after the first results (amendment 2).
- New arm: the scaled residual (pi0's chunk + 0.53 × (command − pi0's translation)), the residual at FRS's strength, which the runs above did not have.

| Method | Named object lifted (≤ 400 steps) | In the basket, steered (95 % CI) | In the basket, handoff (95 % CI) | Steered only / handoff only (p) |
|---|---:|---|---|---:|
| pi0 alone (no steering) | 4 | 1/30 | 1/30 (the same run) | – |
| plain DSRL | 16 | 7/30 (0.12–0.41) | 10/30 (0.19–0.51) | 1 / 4 (0.38) |
| paper's FRS | 26 | **19/30** (0.46–0.78) | 19/30 (0.46–0.78) | 3 / 3 (1.0) |
| paper's FRS + DSRL | 25 | 6/30 (0.10–0.37) | 16/30 (0.36–0.70) | 1 / 11 (0.006) |
| mapper | 27 | 13/30 (0.27–0.61) | **22/30** (0.56–0.86) | 0 / 9 (0.004) |
| mapper + DSRL | 26 | 12/30 (0.25–0.58) | 17/30 (0.39–0.73) | 3 / 8 (0.23) |
| residual (translation replaced by the command) | 23 | 13/30 (0.27–0.61) | 20/30 (0.49–0.81) | 0 / 7 (0.016) |
| scaled residual 0.53 | 24 | 11/30 (0.22–0.54) | 17/30 (0.39–0.73) | 0 / 6 (0.031) |

- **Steered (the planned read-out): the paper's FRS places most (19/30).** It is ahead of the scaled residual (9 · 1, p = 0.021).
  It is not clearly ahead of the mapper (19 against 13; 8 · 2, p = 0.11) or the residual (19 against 13; 9 · 3, p = 0.15).
  Primary comparison: mapper + DSRL 12 against FRS + DSRL 6 (7 · 1, p = 0.070).
- **FRS + DSRL lifts but does not carry.** It lifts 25 objects and places 6, against 19 for FRS alone (0 · 13, p < 0.001). In 17 episodes the object last leaves the hand 10 cm or more from the basket.
  At those moments the gripper action is mostly "open": 26 such events with an open gripper in this arm, none in FRS alone.
  This fits the weakness found above: the paper's reference leaves the gripper's noise near pi0's switching point, and the actor's push crosses it.
  Turning only the actor off after the lift, while the FRS centre keeps steering, gives 13/30 (10 · 3, p = 0.09). Turning both off gives 16/30.
- **Our steering after the lift costs successes.** With the handoff, the mapper places 22 instead of 13 (0 · 9, p = 0.004) and the residual 20 instead of 13 (0 · 7, p = 0.016).
  Scaled residual 0.53: 17 instead of 11 (p = 0.031). FRS is unchanged (19 and 19).
  The traces point at the carrying height. On its own, pi0 lifts the object well above the basket wall, whose top is about 15 cm above the basket origin.
  For the mapper's grasps, the object peaked 20 cm or more above the basket origin in 19 of 27 carries, and 16 of those 19 ended in the basket.
  Steered, the hand is held 16 cm above the basket origin, so the object travels at wall height: 20 cm or more in 1 of 27 carries.
  The steered mapper lets go at the basket without the object ending inside in 10 episodes, the handoff in 2. This is an observation from the traces, not a tested cause.
- **Handoff: no method stands out.** Mapper 22, residual 20, FRS 19, scaled residual 17, mapper + DSRL 17, FRS + DSRL 16 (pairs: p ≥ 0.23; primary 17 against 16, p = 1).
  Every steered grasp places far more than pi0 alone (1/30; at least 16 · 1, p < 0.001).
  Against plain DSRL (10/30), the mapper (15 · 3, p = 0.008) and the residual (14 · 4, p = 0.031) are ahead. FRS (p = 0.064) and the two DSRL centres (p = 0.17 and 0.21) are not clearly ahead.
  Through the whole task, the noise routes give no gain over the residual here.
- Checks:
  - same noise twice, difference 0;
  - LIBERO's check on the soup equals the environment's success in every chunk;
  - every variant shares its main arm's grasp phase exactly (same object, same step in 30 of 30);
  - the arms without an actor repeat the earlier evaluation of their grasp exactly.
  - The DSRL arms do not. The torch actor on the CPU gives outputs that differ by up to 7 × 10⁻⁷ with the batch size, and this run calls it one episode at a time.
    The difference grows over long episodes: plain DSRL lifts 16 here against 12 before, and 77–90 % of the DSRL episodes end the grasp phase as before.
    The lift counts of the DSRL arms above (and in the direction-command runs) therefore carry a few episodes of numerical noise on top of the sampling noise.
- Caveats: one task, one RL seed, n = 30. The actors were trained for the lift, not for the carry. The carry phase is the one of `frs_vs_residual`, never tuned for this scene.
  The trace has one row per 8-step chunk and uses the bodies' origins. `frs_vs_residual` uses the same 16 cm container point, so its placement numbers may be held down in the same way; that was not tested.

<p><img src="../../../results/mapper_vs_frs/retarget_rl/placement/fig_place.png" width="90%" alt="retarget_rl, object into the basket"></p>

*Per method: grey = named object lifted; blue = in the basket when the commander keeps steering to the basket after the lift; orange = in the basket when pi0 alone finishes after the lift. 30 episodes per bar.*

<p><img src="../../../results/mapper_vs_frs/retarget_rl/dsrl/fig_dsrl.png" width="90%" alt="retarget_rl step 1 evaluation and training curves"></p>

*(a) Evaluation over training (30 episodes per point); dashed lines are the arms without RL. (b) Training episodes, rolling
mean of 50, stochastic actor. The no-RL residual from `hybrid_gripper` (0.90) is not drawn; it equals the FRS centre line.*

## Conclusion

- **The work is done by the centre, and the centre is the controller's residual in another form.** The best noise arm,
  the FRS centre (27/30), is that residual inverted through pi0, and it ties the residual itself (27/30). DSRL in the 7-dim
  noise space around the centre adds nothing in 800 episodes: +1 episode with the mapper centre, −5 with the FRS centre.
- FRS gives noise much nearer to ordinary than the mapper (1.9 against 5.8) and four more successes than the mapper's
  centre (27 against 23, not significant), but no success beyond the residual.
- This corrects the first reading of `retarget_rl`. "Mapper centre + DSRL beats residual RL" holds (25 against 19, p = 0.03), but
  residual RL was dragged down by its own training: without RL the residual is 27/30.

## Caveats

- One task (46), x/y targets taken from the simulator, one RL seed per arm, 30 evaluation episodes per arm. Differences of
  a few episodes are within noise; the Wilson intervals of 23–27/30 overlap.
- FRS here inverts the residual's chunk (pi0's chunk + u). FRS's own reference keeps only the translation, sets rotation
  and gripper to 0 and averages the noise over the rows (its App. C/D). Its own gate would differ too: here the gate comes
  from the mapper so that only the centre changes.
- The FRS arms take 3 network passes per chunk (the mapper arms 2); the FRS run took 2.6 GPU hours.
- Two more parts have only their reports: how far noise pushes and residuals reach ([reach](../../../results/mapper_vs_frs/retarget_rl/reach/summary.md), stopped after 19 episodes) and
  the transfer of the task-46 actors to tasks 46–59 ([transfer](../../../results/mapper_vs_frs/retarget_rl/transfer/summary.md)).

Files: [summary.md](../../../results/mapper_vs_frs/retarget_rl/dsrl/summary.md), [summary.json](../../../results/mapper_vs_frs/retarget_rl/dsrl/summary.json). Code:
`experiments/mapper_vs_frs/retarget_rl/` (`dsrl.py`, `analyze_dsrl.py`, `direction_commands*.py`, `place_eval.py`).
