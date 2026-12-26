# `pusht`: when the data really has two modes, does noise steering beat an action residual? (Push-T)

Status: done 2026-12-18 (results in the [README](README.md)).

## 1. Question
On LIBERO, noise steering showed no closed-loop advantage over an action residual under any experiment's decision rule
(`vlm_planner`, `truncated_noise`, `scripted_command`, `oracle_selection`). One explanation is that LIBERO's demonstrations hold one way of doing things, so there is nothing for the noise to select. `pusht` tests that
explanation where we control the data:
- **Q1**: does a flow policy trained on two-mode data put the mode in its noise, and does the same policy trained on
  one-mode data lose it?
- **Q2**: if the modes are there, does choosing one through the noise beat pushing the actions?

## 2. Why not plain Push-T
Push-T is the usual example of two modes (go around the T on the left or on the right), but the evidence conflicts:
- Diffusion Policy (arXiv 2303.04137, Fig. 3): the policy "learns both modes and commits to only one mode within each
  rollout".
- Much Ado About Noising (arXiv 2512.01809, Sec. 3.2): at Push-T's symmetry axis, "we observe single clusters rather
  than distinct modes".

If we trained on the human data only and found one mode, we would learn nothing about noise steering. So `pusht` **builds
the modes into the data**. The goal T is its own mirror image across its stem axis (the line x + y = 512; checked
numerically). Mirroring a demonstration therefore gives another valid demonstration that goes around the other side:
position (x, y) → (512 − y, 512 − x), block angle θ → π/2 − θ.

| training set | content | modes |
|---|---|---|
| `both` | every human demo + its mirror image | two by construction, 50 / 50 at symmetric states |
| `one-side` | every demo in whichever version first goes around on the right, each used twice | one |
| `human` | the original demos | unknown, measured |

`both` and `one-side` have the same size, quality and physics. **Only the number of modes differs**, so a difference
between them is caused by the modes.

## 3. Setting
| item | value |
|---|---|
| Environment | `gym-pusht` 0.1.8, 10 Hz, 300 steps, reward = coverage of the goal |
| Python | new conda env `pusht` with PyTorch built for CUDA 12.8 or later. The OpenPI venv is left alone: its PyTorch has no kernels for this GPU, and its pymunk 7 is excluded by gym-pusht |
| Data | Diffusion Policy's `pusht.zip` (31 MB, about 200 human demos); 10 % of episodes held out, mirror images kept with their original |
| Observation | state, last 2 steps: pusher x y, block x y, cos θ, sin θ. No images, so perception cannot be the cause of a result |
| Action | target pusher position; chunk of 16, execute 8 |
| Policy | flow matching, 1-D temporal U-Net, ~20 M parameters, 10 Euler steps, noise at t = 1 as in pi0. Noise = 16 × 2 numbers |
| Control policy | same network trained as plain regression on `both` (should average the two sides) |
| Trainings | flow on `both` × 3 seeds, `one-side` × 3, `human` × 1; regression × 1 |

Test states:
- **Symmetric** (40): block and pusher on the mirror axis, with the pusher on the side from which it must go around. Also
  shifted off the axis by 5 / 10 / 20 / 40 px, to see how wide the two-mode region is.
- **Ordinary** (120): from held-out demos.
- **Random starts** (50): the environment's own resets, for task performance.

**Side** = the direction in which the pusher turns around the block before first contact (at most 40 steps).

## 4. Part A: is the mode in the noise?
64 noises per state, for every policy:
- `variance_share`'s metrics unchanged: noise share, Jacobian, linear R², two clusters beyond a Gaussian.
- Side split over 64 rollouts of 40 steps, and how often a rollout changes side when the next chunk is re-sampled.
- Can the side be read from the noise? Linear probe with 512 noises (`noise_diversity`'s 32 were too few, see `mode_commitment`).

**Gates before Part B**
- G1, the policy works: mean best coverage on random starts ≥ 0.80 for `human` and `both` (Diffusion Policy reports
  0.91–0.95 with state input).
- G2, the modes exist: the rarer side has ≥ 25 % of rollouts at half or more of the symmetric states for `both`, and ≤ 5 %
  for `one-side`.
- If G2 fails for `both`, flow policies drop modes even when the data has them 50 / 50. That is a result by itself: stop
  and report.

## 5. Part B: noise against residual
Command: "go around on side S", where S is the side the policy would **not** have taken with the same noise. The command
acts on the first chunk only, or on every chunk until contact. 100 paired episodes per arm and data set.

| arm | what |
|---|---|
| policy alone | no command (reference) |
| noise push | one shared direction (mean noise of side S minus the other side), fitted on separate states, strength ≤ 2 sigma |
| matched residual | constant action offset that moves the pusher as far as the noise push does |
| best residual | the same offset, strength tuned on separate states |
| best of 8 | sample 8 chunks, keep one that goes to side S |
| random push | random noise direction, same size (control) |

**Main metric**: side obeyed AND best coverage ≥ 0.80. Also: side obeyed alone, coverage alone, jerkiness, noise size
|z|²/n, and distance from the policy's own actions.

## 6. Decision rule (fixed before the run)
| result | meaning |
|---|---|
| noise push ≥ best residual + 20 points on `both` (paired test p < 0.05), and no such gain on `one-side` | Noise steering is useful exactly when the data has modes. LIBERO is the wrong testbed |
| noise push within 10 points of the best residual on `both` | Even with real modes, noise is another way to write a residual. The negative result is not only about LIBERO |
| best of 8 ≥ noise push + 10 points | The value is in selecting among samples, not in pushing the noise (as in `oracle_selection`) |
| anything else | mixed; report without a headline |

## 7. Steps
| step | what | done when |
|---|---|---|
| S0 | env + data | demos replayed in gym-pusht reach their recorded coverage |
| S1 | mirror and side labels | mirrored demos replay to the same coverage as the originals; side counts per data set reported |
| S2 | `train.py`; smoke: 1 short training, 2 states | loss falls; same noise → same action; time per training measured |
| S3 | 8 trainings | G1 |
| S4 | Part A | G2 |
| S5 | Part B | 100 paired episodes per arm |
| S6 | analysis → `results/multimodal_policies/pusht/`, section in the README | |

Training time is unknown until S2. The policy is about 20 M parameters
against pi0's ~3 B, so memory is not a concern.

**Extensions, only with a separate go-ahead**
- E1: fine-tune the `both` policy on `one-side` data and track the noise share. A small copy of `noise_diversity` (base model)'s base →
  fine-tuned comparison, where the cause is known.
- E2: Multimodal Block Pushing (two blocks, any order): modes of task order instead of side. It is the counterpart of
  `subtask_order`.

## 8. Caveats
- 50 / 50 modes are the most favourable case for noise steering. A win here shows it can work, not that real robot data
  is like this.
- The side label covers the first approach only. Later in an episode both sides can be needed, so `one-side` still
  holds some left-side motion; S1 reports how much.
- A small policy on states, not a VLA: `pusht` isolates the role of the data and says nothing about language or vision.
- The environment's walls are 1 px off mirror symmetry.

## 9. Implementation notes (written before the results)
- S0 / S1 passed: the 206 demos replay exactly (pusher and block error 0 px); they end at a median coverage of 0.90, and
  the mirrored demos reach the same values. 165 of 206 demos turn >= 30 deg around the block before first contact, 88 one way and 77 the
  other. After the first contact the `one-side` set still holds as many turns to one side as to the other (caveat 2).
- Side = sign of the angle the pusher sweeps around the block's centre of mass before first contact (or 40 steps);
  below 30 deg it counts as "none". `one-side` keeps the positive sign for every demo.
- Trainings: 19 M parameters, 40,000 steps of 512 windows, AdamW 3e-4 with cosine decay, weight averaging.
- Symmetric states: 40 for testing and 40 others for tuning. In half of them the block must move along the stem, in the
  other half against it.
- The commanded side is the opposite of what the policy does with the same noise, so "policy alone" obeys 0 % by
  construction. "Alone, new noise" is the fair chance level.
- Noise push: the component along the shared direction is **set** to c (0.5 / 1 / 1.5 / 2), not added.
- Residuals push along the tangent around the block, recomputed at each chunk: they know where the block is. Strengths
  10-160 px. The best residual is tuned per variant (first chunk / until contact).
- Best of 8 uses the predicted chunk's own turn around the block, no simulator.
- The decision compares the variants chosen on the tuning states; both variants are reported.

## 10. Amendment after the first policy (2026-12-18 10:45; only `flow_both_s0` had been evaluated)
**What happened.** `flow_both_s0` passes G1 (best coverage 0.954) and fails G2: no symmetric state has ≥ 25 % on the rarer
side. The 20 training windows nearest to each checked symmetric state turn 10 / 10, so the data is as intended. On held-out observations
the policy is 14 px from the recorded chunk but spreads only 0.8 px over noises: it ignores the noise and is confidently wrong.
By section 4 the registered Part B stops here if the other seeds agree, and "flow policies drop modes even when the data has
them 50 / 50" is the result.

**Hypothesis.** Memorisation: a continuous observation occurs once in the data, with one chunk, so a long-trained network can
fit the data without using the noise. Prediction: early in training the modes are there; with more steps the spread falls while
the training error falls.

**Follow-up (post hoc, reported separately from the registered result):**
1. Snapshots at 1k, 2k, 5k, 10k, 20k steps for the policies trained from here on; part A on each, plus error and spread on
   training and held-out windows (`memorize.py`).
2. Part B on the **latest** snapshot step at which `both` passes G1 and G2 (mean over seeds). If no step passes both, part B is
   not run on snapshots.
3. Part B also on the final 40k policies, to see what a noise push does to a policy that has dropped its modes.

The arms, tuning procedure, metric and thresholds of sections 5 and 6 stay unchanged.

**Noise arm corrected (before any part B run).** "One shared direction for side S" cannot work: which way the pusher must move
for side S depends on the end of the block it starts from (the side direction has cosine -0.94 between the two kinds of symmetric
state). The residual arm already used the local tangent, so the noise arm now does too: one shared 32 x 2 map from noise to
the pusher's x / y motion, fitted on the tuning states, gives the push direction for the tangent toward S.

**Residual strengths extended to 300 px** (from 160), after a 20-episode smoke run on `flow_both_s1_k1` tuned the residual to the top of
the grid. This only helps the baseline.

**Snapshot chosen (2026-12-18 11:49, before any part B run):** `both`, states with the rarer side ≥ 25 %, seeds 0 / 1 / 2: 2k steps
0.97 / 0.78 / 0.38 (mean 0.71, coverage 0.93); 5k steps 0.55 / 0.20 / 0.50 (mean 0.42, fails G2). At 10k and 20k only seed 1 was
available (0.15, 0.10). Part B therefore uses the **2k** snapshots. Seed 2 alone does not reach the 0.5 gate at 2k.

**The 2k `one-side` policies are not a one-mode control (2026-12-18 12:10, before any part B result).** On symmetric states their rarer side
takes 0.49 (seed 0) and 0.35 (seed 1) of rollouts, far above the 0.05 of G2; the final (40k) `one-side` seed 0 has 0.03. Probable
reason: only the first turn was made one-sided, turns after the first contact are still 50 / 50 in that data, and an under-trained
network carries them over to the start states. Consequence for reading part B:
- the control "policy without a second mode" is the **final** `one-side` policy (and the final `both` policies, which lost theirs);
- the 2k `one-side` results are still run and reported, as further policies that have both modes, not as a control;
- the section 6 rule "noise wins only where modes exist" compares the 2k `both` policies with the final `one-side` ones. These also
  differ in training length, so this contrast is weaker than the registered one (same training length, different data).

**Final `one-side` policies (2026-12-18 12:50).** Seed 1 takes the rarer side in 0.38 of rollouts, but in no state are both sides at ≥ 25 %: it picks
one way per state, and at some states the way that is not in its first-turn data. So it is still a policy without a choice at a given state
(what the control needs), but the 0.05 threshold of G2, which pools over states, is not met by this seed and is reported as it comes out.
