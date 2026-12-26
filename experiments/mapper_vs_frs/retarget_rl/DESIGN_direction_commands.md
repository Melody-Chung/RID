# `retarget_rl` add-on: the paper's FRS on "grasp the other object"

Written 2026-12-21, before any run. The comparison should be with **the paper's FRS** (arXiv 2606.13675).

**Why.** The arm called "FRS centre" in the direction-command runs (27/30) is not the paper's method. It uses only the paper's inversion step: the displacement comes from our
controller, which knows how far the target is. The paper's FRS gets a coarse direction per axis (−1 / 0 / +1), no distance.

**Design.** Same task (libero_90 #46, told "alphabet soup", target = cream cheese / ketchup / tomato sauce), same 30 evaluation starts (seeds 140–149 × 3 targets), same noise
streams and success rule (the named object is the first one lifted > 3 cm) as `retarget_rl` step 1. No training.
- **Commander = the one of `frs_vs_residual`** (, stand-in for the VLM): once per 8-step chunk a sign per axis (deadband 1 cm) toward a point 8 cm above the target's start position, speed
  0.8 cm/step (0.3 within 5 cm). It says nothing once the hand is within 3 cm (x/y) and 3 cm (z) of that point, and starts again beyond 10 cm or after 48 steps without a lift.
- Arms, all with exactly these commands:
  | arm | in a commanded chunk |
  |---|---|
  | `frs_paper` | reference = commanded translation, rotation 0, gripper 0, padding 0; 10 reverse-Euler steps; noise averaged over the chunk; padding noise fresh; decode |
  | `map_dir` | pi0's noise + the mapper's push for (commanded − pi0's own) translation |
  | `res_dir` | pi0's chunk with the translation replaced by the command (`frs_vs_residual` `direct`) |
- Steering is not stopped at the first gripper close (unlike step 1), because the paper's reference holds the gripper halfway. Horizon 304 steps = the longest episode of step 1.

**Read-out.** Paired on the 30 starts, exact McNemar: `map_dir` − `frs_paper` (primary), `res_dir` − `frs_paper`, and each against pi0 alone (0/30). n = 30 only shows large differences.
Whatever comes out, the number to quote for FRS is `frs_paper`; the position-based bars need the label "target position given".

**Not covered.** The paper's DSRL stage (FRS successes → DSBC → DSRL). "FRS + DSRL" in [DESIGN.md](DESIGN.md) is DSRL around our position-based centre, not the paper's pipeline.
Oracle commander instead of a VLM; one task; pi0 instead of the paper's pi0.5.

## Result (2026-12-21, 19:21; `runs/mapper_vs_frs/retarget_rl/frs_paper`, smoke on seed 139 not counted)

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
  A strength-matched mapper was not run here.
- n = 30, one task, an oracle commander. The paper's DSRL stage was not run.

## + DSRL (written 2026-12-21, before any run; `direction_commands_dsrl.py`)

"FRS + DSRL" (22/30) is DSRL around the target-aware FRS centre of step 1. This add-on runs DSRL around the paper's FRS above.
- Commander, episode rules (no stop at a gripper close, horizon 304), noise streams and the 30 evaluation starts: as `frs_paper` above.
- Actor, SAC, reward and training: as step 1 (7-d action a in [−1, 1] added as b · P(a), b = 1, the same on every chunk row; 800 episodes on starts 100–129;
  eval every 200 episodes; one RL seed). Reward per chunk = (hand–target horizontal distance before − after) / 10 cm; +10 when the named object is the first
  one lifted > 3 cm. The episode ends at the first lift or at 304 steps.
- The actor acts on every chunk: commanded chunk z = z_FRS(command) + b · P(a); silent chunk z = z0 + b · P(a).
- Actor input (15 numbers, as step 1): hand, gripper, target − hand, named object − hand, distance, chunk index, pi0's predicted x/y motion, and the
  command (3) in place of step 1's centre push and out-of-range flag.
- `pfrs_center` = the actor at 0. It must repeat `frs_paper` (26/30) on the same starts; `sanity.json` gives the share of episodes with the same outcome.
- Read-out, paired on the 30 starts (exact McNemar): `pfrs_dsrl` against `pfrs_center` (does RL add anything), against `map_dir` and `res_dir` (the same commands,
  no RL), and against step 1's `frs_dsrl` / `shift_dsrl` (target position, different episode rules: a side note only).
- Not covered: the paper's DSBC stage; a residual or mapper with RL under the same direction commands; more RL seeds.


## With DSRL: FRS + DSRL against mapper + DSRL (written 2026-12-23, before any run; `run_directions.sh`)

Added on 2026-12-23: the full comparison (plain DSRL · FRS + DSRL · mapper only · mapper + DSRL; "FRS + DSRL" was marked "not run yet" there). The add-on above had failed on 2026-12-22 before its first
episode (`parse_args` missing in the module; nothing was run). It is started again, with two more arms so that all bars follow the same rules:

| Arms (`--center`) | Centre in a commanded chunk | DSRL on top |
|---|---|---|
| `pfrs_center`, `pfrs_dsrl` (`frs`) | the paper's FRS | as above |
| `pmap_center`, `pmap_dsrl` (`mapper`) | our mapper, **the one of `frs_vs_residual`** ( `map_lam`): push solved per chunk toward 0.53 × (command − pi0's own translation), not step 1's full-strength open-loop push (`map_dir`, 18/30) | the same |
| `pplain_center`, `pplain_dsrl` (`none`) | pi0's own noise (centre arm = pi0 alone) | the same |

- Everything else is equal: direction-only commander, episode rules, 30 evaluation starts, noise streams, actor inputs, SAC, 800 training episodes, RL seed 0. Order: frs, mapper, none.
- **Primary**: `pmap_dsrl` − `pfrs_dsrl` at 800 episodes, paired on the 30 starts, exact McNemar. Secondary: `pmap_center` − `pfrs_center`; each `_dsrl` − its centre; each `_dsrl` − `pplain_dsrl`.
- **Reading**: p < 0.05 → the better one is named; otherwise "no difference shown" (n = 30 shows only differences of about 8 episodes or more). The last evaluation is used, not the best one.
- One RL seed per arm, one task, an oracle commander.

### Result (2026-12-24, `runs/mapper_vs_frs/retarget_rl/panel_b`, `results/mapper_vs_frs/retarget_rl/direction_commands`)

pi0 alone 3/30 · plain DSRL 12/30 · FRS 26/30 · FRS + DSRL 25/30 · mapper 27/30 · mapper + DSRL 25/30. **Primary: 25 against 25, 4 · 4, p = 1: no difference shown.** Mapper − FRS without RL: 27 against 26, p = 1. DSRL adds
nothing to either centre. The `frs` centre repeated the 30 episodes of 2026-12-21 exactly. Full table and caveats: [README](README.md).

Why DSRL adds nothing (analysis 2026-12-25; `gripper_check.py`, `runs/mapper_vs_frs/retarget_rl/gripper_check`): little room (the centres fail 3–4 of 30), RL learned speed rather than success (successful episodes end about 8 steps sooner), the mapper + DSRL loses ketchup episodes by closing farther from the bottle, and FRS + DSRL closes the gripper at the start in 10 of 30 episodes because the paper's gripper-0 reference leaves the gripper noise at +1.5, within the actor's ±1 of where pi0 closes. Details: [README](README.md#why-dsrl-adds-nothing-here).


## Placement evaluation (written 2026-12-26, before any run; `place_eval.py`, `run_directions.sh`)

The same arms evaluated again with the real goal: **the named object put into the basket**, not only lifted > 3 cm. No new training: the three
trained actors (ep800 checkpoints, `runs/mapper_vs_frs/retarget_rl/panel_b/*/p*_dsrl/ckpt.pt`) are evaluated again.
- **Until the named object is first lifted, nothing changes**: the same 30 evaluation episodes (initial states 140–149 × 3 targets), noise streams, commander,
  centres and actors as the last evaluation above. This part must repeat the old evaluations episode for episode (same first lift at the same step).
- **After the named object is lifted the episode goes on**, with the container phase of the `frs_vs_residual` commander:
  - while the object is held (lifted > 3 cm and within 12 cm of the hand), the target is a point 16 cm above the basket. Within 3 cm horizontally and 4 cm
    vertically the commander goes silent, so pi0 lowers and releases by itself. It resumes beyond 10 cm, and re-issues the target after 48 silent steps (at most 6 times);
  - if the object is no longer held and not in the basket, the target goes back to 8 cm above the object's current position (re-grasp);
  - the gripper is never commanded.
- **Success** = LIBERO's predicate In(named object, `basket_1_contain_region`), checked after every 8-step chunk. The episode ends at success or at 400 steps
  (LIBERO's libero_90 limit, also `frs_vs_residual`'s). A first lift of another object still ends the episode as a failure.
- **Main setting**: every arm keeps working as in the grasp phase. The actor's target inputs (target − hand, distance) follow the commander's current target,
  i.e. the basket while carrying.

| Arm | Commanded chunk | RL |
|---|---|---|
| pi0 alone | pi0's noise | – |
| plain DSRL | pi0's noise + actor | ep800 actor |
| paper FRS | paper FRS noise | – |
| paper FRS + DSRL | paper FRS noise + actor | ep800 actor |
| mapper | pi0's noise + push solved toward 0.53 × (command − pi0's translation) | – |
| mapper + DSRL | the same + actor | ep800 actor |
| residual | pi0's chunk with the translation replaced by the command (`frs_vs_residual` `direct`; the 2026-12-21 `res_dir`) | – |
| scaled residual | a0 + 0.53 × (r − a0) on dims 0–2 (the scaled residual of `frs_vs_residual`; new here) | – |

Variants, run after the main arms:
- **actor off after the lift** (the three DSRL arms): the actor was trained only to reach and lift. Does it help or hurt the carry?
- **no steering after the lift** (paper FRS, mapper, residual): does pi0 carry the held object to the basket by itself? (It is told "alphabet soup" throughout.)

**Read-out.**
- Per arm: placed / 30 with a Wilson 95 % interval; per target; named lift (the old metric, within 304 and within 400 steps); the share of named lifts that
  end in the basket; steps to placement; drops; the alphabet soup put in the basket (the task's own goal), as side information.
- Paired exact McNemar: mapper + DSRL − paper FRS + DSRL (primary, as before); each DSRL arm − its centre; mapper − paper FRS; every arm − residual and − scaled
  residual; each centre + DSRL − plain DSRL; each variant − its main arm.
- p < 0.05 names the better arm, otherwise "no difference shown". n = 30 shows only differences of about 8 episodes or more.

**Sanity.** Same noise twice gives the same action. The grasp phase repeats the old evaluations (share of episodes with the same first lift at the same step:
must be 1.0 for the seven arms that have one). The In check for the alphabet soup agrees with `env.check_success()` at every chunk end.

**Caveats.** The actors were trained to reach and lift (reward for the lift only), so the carry is outside their training. One RL seed, one task, an oracle
commander. pi0 is told "alphabet soup" throughout, so whether it releases over the basket is pi0's own behaviour.

**Amendment (2026-12-26, after the smoke, before the full run).** The trained actor (torch, CPU) gives slightly different outputs for different batch sizes
(batch 8 against 3: up to 6e-7). Once the episodes last longer, the batch of active episodes is no longer the one of the old evaluation, so the DSRL arms cannot
repeat it bit for bit: in the smoke, 1 of 3 paper FRS + DSRL episodes lifted at step 64 instead of 80 (all three still lifted the named object). The actor is now
called one episode at a time (batch 1), so its output no longer depends on the schedule, and a DSRL arm and its "actor off" variant see the same actor
outputs until the lift. The check against the old evaluation stays exact for the arms without an actor. For the three DSRL arms it is reported (same lift
outcome, same lift step), not required. Their grasp-phase numbers can therefore differ by a few episodes from the 25 / 25 / 12 above.

**Amendment 2 (2026-12-26, after the 14 planned arms, before the next three).** The first results showed that the arms with nothing after the lift
place more than the steered ones (mapper 22 against 13). So that every method can also be read as "steer to the grasp, then pi0 alone", three arms were added:
paper FRS + DSRL and mapper + DSRL with the actor and the centre both off after the lift, and scaled residual 0.53 with nothing after the lift. The "handoff"
read-out and its paired tests (the same pairs as the steered ones) were chosen after seeing the first results. The failure categories and drops are now
computed from the per-chunk trace for every arm, because the in-run drop counter is only updated while the commander runs.

### Result (2026-12-26)

Full tables: `results/mapper_vs_frs/retarget_rl/placement/summary.md`; the record is in the [README](README.md).

| Method | Lifted | In the basket, steered | In the basket, handoff |
|---|---:|---:|---:|
| pi0 alone | 4 | 1 | 1 |
| plain DSRL | 16 | 7 | 10 |
| paper FRS | 26 | **19** | 19 |
| paper FRS + DSRL | 25 | 6 | 16 |
| mapper | 27 | 13 | **22** |
| mapper + DSRL | 26 | 12 | 17 |
| residual | 23 | 13 | 20 |
| scaled residual 0.53 | 24 | 11 | 17 |

- Steered (the planned read-out): paper FRS 19/30 is best; it beats the scaled residual (p = 0.021), not clearly the mapper (p = 0.11) or the residual (p = 0.15).
  Primary: mapper + DSRL 12 against FRS + DSRL 6, p = 0.070, no difference shown.
- FRS + DSRL loses the object on the way (17 episodes), mostly with the gripper opening far from the basket; actor off after the lift 13, everything off 16.
- Steering after the lift costs successes for the mapper (13 against 22, p = 0.004), the residual (13 against 20, p = 0.016) and the scaled residual (11 against 17, p = 0.031).
  The traces suggest the carrying height: pi0 alone lifts the object above the basket wall, the 16 cm container point keeps it at wall height.
- Handoff: no difference shown between any two steered methods (p ≥ 0.23); all well above pi0 alone.
- Sanity: determinism 0; In(soup) = env success everywhere; variants share their main arm's grasp phase in 30/30; the arms without an actor repeat the old
  grasp evaluation exactly; the DSRL arms match it in 77–90 % of the episodes (amendment 1).
