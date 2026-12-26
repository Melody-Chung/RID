# `oracle_selection`: How much of pi0's failure can be fixed by choosing its noise? (oracle selection, closed loop, pi0-LIBERO)

## Question
Every noise method so far (templates, the `vlm_planner` mapper, `truncated_noise` truncated sampling, C1 probe directions) was compared
with an action residual or a cheap best-of-N, never with the **best that choosing among pi0's own noises could do**.
If even an oracle that sees the future in the simulator cannot turn pi0's failures into successes by picking which
noise to decode, then no noise-space method can, and the noise line ends with "noise ≈ residual, except gripper mode
switching" (`decision_points`). If the oracle fixes many failures, the next question is how to find that noise without the oracle.

The oracle is **not a method**: it uses privileged simulator state and look-ahead. It measures how much room there is.

## What "the oracle" is
At every chunk boundary (every 8 executed steps):
1. Snapshot the simulator (state s_t).
2. Draw K candidate noises z_1..z_K ~ N(0, I) and decode them (one batched pi0 call) → K action chunks.
3. For each candidate k: restore s_t, execute its 8 steps, then **continue with pi0 alone for L more steps** using a
   continuation noise stream that is the same for all K candidates (common random numbers, so candidates differ only
   in their own chunk). Read the ground-truth score at the end (or the success step, if it happens earlier).
4. Restore s_t, execute the 8 steps of the best-scoring candidate, and repeat from the new state.

L > 0 matters: a pure 8-step greedy score is myopic (closing the gripper costs progress for a few steps before the
lift shows up, so a greedy distance score may never choose to grasp). L = 24 (three more chunks) sees the lift.

### Score (pick-and-place, from simulator ground truth; higher is better)
| situation at the end of the look-ahead | score |
|---|---|
| task success at look-ahead step j | 1000 − j |
| holding (`truncated_noise` definition: object within 6 cm of the hand and lifted > 3 cm) | 100 − horizontal distance(object, container) (cm) |
| not holding | −distance(hand, object + 3 cm up) (cm) − 5 × knock |

knock = horizontal displacement of the object from its episode-start position beyond 1 cm, while not held (cm). A
constant across candidates (e.g. an earlier knock) does not change the choice.

## Arms
| arm | candidates per chunk | note |
|---|---|---|
| `pi0` | 1 plain noise | pi0 alone; also noise stream 0 of `pass8` |
| `pass8` | — | 8 independent pi0-alone episodes per initial state (noise streams 0–7). Needs no score |
| `oracle_noise` | K = 8 plain N(0, I) noises | the ceiling for selecting among pi0's own outputs |
| `oracle_resid` | candidate 0 = pi0's chunk from one noise; 1..K−1 = that chunk + a random residual | control: does choosing among residuals do as well? |
| `greedy_noise` (ablation, task 46 only) | K = 8, L = 0 | how much the look-ahead matters |

`oracle_resid` residuals are matched in spread to the noise candidates **at the same state**: decode the K noise
candidates (not executed), take the per-axis sd s of their mean per-step xyz action, draw a constant xyz offset per
candidate from N(0, diag(s²)); flip the base chunk's gripper sign with probability q = the share of noise candidates
whose mean gripper sign differs from the base. Same action-space diversity, but not shaped by pi0.

## Tasks and episodes
libero_90 46 (alphabet soup → basket) and 58 (ketchup → tray), initial states (seeds) 100–109, max 400 steps,
8-step chunks: the same as `truncated_noise`, where pi0 alone scored 2/10 and 0/10 per error level. Task 33 (close the microwave)
needs a door-angle score; added only if the pick-and-place result is positive.

## Implementation (`run_oracle.py`, `analyze.py`, `run.sh`)
- 8 simulator workers run the same episode. Each committed chunk is executed by every worker, so they stay in the same
  state (hand positions compared after every commit; the run stops if they differ by > 1e-5 m). Between commits worker k
  tries candidate k from its own local snapshot; no snapshot crosses processes.
- Decoding is batched over up to 8 different observations in one pi0 call (batch 8, one compiled shape).
- Noise streams: `pass8` stream s = `default_rng(1000·seed + s)`; the oracle's candidate 0 comes from stream 0, so with
  K = 1 and L = 0 it is exactly pi0 alone (checked: `oracle_k1`).
- Failure phases: "reached" = hand within 3 cm of the object horizontally and < 8 cm above its origin; "knocked" =
  object moved > 5 cm horizontally before any hold.
- CPU smoke (2026-12-15, `runs/planner_steering/oracle_selection/smoke_cpu`, 2 workers, 16 steps): same noise twice 0, batched decoder vs
  backend 0, snapshot replay 0, worker disagreement 0, `oracle_k1` vs pi0 alone 0 m. 8 workers + pi0 compiling on CPU
  ran out of RAM (31 GB), so the 8-worker setup is first exercised by the GPU smoke.

## Steps
**S0 smoke** (`runs/planner_steering/oracle_selection/smoke`, task 46, 1 seed, `--max-t 48`, K = 2, L = 8). Done when:
- restore + replay of the same chunk gives the same state (max error ≤ 1e-6), in every worker; a snapshot taken in one
  worker and restored in another replays identically (if not: run the candidates serially in one worker);
- `oracle_noise` with K = 1 reproduces the `pi0` episode of the same noise stream exactly (hand trajectory identical);
- same noise → same action (determinism);
- time per chunk is logged (used to fix K and L for the full run).

**S1** `pi0` + `pass8`: 2 tasks × 10 seeds × 8 streams = 160 episodes (~1.6 h).

**S2** `oracle_noise` and `oracle_resid`: 2 × 10 × 2 = 40 episodes, every seed (also those pi0 solves).
Candidates run in parallel simulator workers (8). Estimate ~3–4 min per 400-step episode → ~2.5 h; serially ~8× more,
then K = 8, L = 16.

**S3** `greedy_noise` on task 46 (10 episodes).

**S4** analyze on CPU into `runs/planner_steering/oracle_selection/report/`.

## Metrics
- Success (per task and pooled, out of 10 / 20), steps to success, step of the first hold.
- `pass8`: share of initial states solved by at least one of 8 streams; per-state success rate.
- Per chunk: how often the chosen candidate differs from candidate 0; score spread across candidates (does the state
  offer a real choice?); selection gain = score(best) − score(candidate 0); split by phase (approach / grasp / carry).
- Failure phase of each failed episode: never within 3 cm of the object (approach); reached it but never held (grasp);
  object knocked > 5 cm before any hold (knock); held but not placed (carry / place).
- |z|²/n of the executed noises (should stay ≈ 1: they are plain samples).

## Decision rule (pooled over the two tasks, 20 episodes per arm)
- **No room**: `oracle_noise` ≤ `pi0` + 3 → choosing among pi0's own noises cannot fix its failures; write up the noise
  line (noise ≈ residual; gripper mode switching as the one exception, `decision_points` / `scripted_command`) and stop.
- **Room, and noise is special**: `oracle_noise` ≥ `pi0` + 6 and ≥ `oracle_resid` + 4 → pi0's own candidates contain
  fixes that random residuals of the same spread do not; next: find them cheaply (C1 probe directions, a learned critic).
- **Room, but from look-ahead search, not from noise**: both oracles ≥ `pi0` + 6 and within 3 of each other → the
  value is in the selector; noise is only one way to propose candidates.
- Otherwise inconclusive: add seeds 110–119 before deciding.

## Caveats
- The oracle is a **lower bound on the true room**: finite K, one continuation sample per candidate, a hand-written
  score, a 24-step horizon. A negative result means "no room reachable by local selection with K = 8"; `pass8` (no
  score) checks it from a different side.
- The score encodes our idea of progress; a candidate pi0 would need for a later step may score badly now.
- 10 initial states per task: differences of 2–3 episodes are within noise.
- The residual control is matched in spread, not in shape; it is a control for "any diversity + look-ahead".
- Two pick-and-place tasks only.
