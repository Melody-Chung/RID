# `noun_routing`: where is the object noun lost between the prompt and the action?

**Question.** `prompt_steering` D: changing the object noun in the prompt barely changes what pi0-LIBERO does; pi0.5-LIBERO
follows it for some objects (closed loop: alphabet soup 6/6, cream cheese 6/6, ketchup 0/6), but at the initial
state both models aim at the same object whatever the noun. Before deciding between an inference-time edit of
intermediate layers and retraining, find **where** the noun stops mattering:

| Break | What it would look like | Fix it points to |
|---|---|---|
| A. the vision-language prefix does not tie the noun to the object | noun tokens do not attend to the named object's image patches; the image tokens do not change with the noun | retraining, or route the target through the image (visual prompt) |
| B. the prefix has it, the action expert does not read it | A passes, but the action tokens put little attention on the noun tokens, muting them changes nothing, swapping them changes little | **inference-time edit**: upweight attention to the noun, steer the prefix |
| C. the action expert reads it but it does not change the motion | swapping the prefix changes the action, but not toward the named object | grounding / retraining |

pi0's prefix (PaliGemma, 18 layers) is bidirectional: image and text tokens attend to each other. The action expert
(18 layers) reads the prefix only through its per-layer key/value cache. So language can reach the action in two
ways: directly (action → text tokens) or through the image tokens that already mixed in the text.

## Setup

| Item | Setting |
|---|---|
| Policies | pi0-LIBERO (H=50, text 48 tokens) and pi0.5-LIBERO (H=10, text 200 tokens incl. discretized state); 10 Euler steps |
| Scenes | `libero_90` 58 "pick up the ketchup and put it in the tray" (5 objects), 46 "pick up the alphabet soup and put it in the basket" (4 objects), the `prompt_steering` D scenes |
| States | seeds 100–109 × 4 stages along a **model-free scripted path** (gripper open), above the centroid of the graspable objects: `init`; `hover_hi` (+15 cm over their median base height); `hover_lo` (+8 cm); `low` (+3 cm). The objects already sit around the initial hand position, so the path mainly descends. The hover stages are where a choice of object has to be made (pi0.5 follows the noun in closed loop but not at `init`). Same states for both models |
| Prompts | the task's own sentence with each graspable object's noun (`prompt_steering` D "own" phrasing) |
| Noise | K=16 shared noises per state (same noises for every prompt and intervention) |

## Measurements (per model)

1. **Behaviour** (`prompt_steering` D metric, replicated on the new stages): object best aligned with the first 10 predicted
   steps (horizontal) → share of noises that aim at the named object; prompt effect vs noise effect on the internal
   action (rows 0–9, 7 dims).
2. **Attention** (per layer, averaged over heads, 10 denoising steps and the action queries): share of the action
   tokens' attention on base image / wrist image / BOS / noun / other prompt words / rest of the text
   (pi0.5: the state string). Also: image tokens' attention to the text inside the prefix.
3. **Grounding** (prefix attention, per layer): do the noun tokens attend to the named object's image patches
   (object positions projected into the base camera, 3×3 patches)? Does the action tokens' attention to an
   object's patches rise when that object is named? Accuracy = the object with the largest (noun-specific)
   attention is the named one; chance 1/5 (58) or 1/4 (46).
4. **Probe**: base-image and wrist-image token values per layer, centred within the state; leave-one-seed-out
   nearest-centroid classifier of the named noun (chance 1/4.5); size of the noun-induced change relative to the
   tokens' norm.
5. **Patching** (decode with a mixed key/value cache; pairs: true-target prompt ↔ each other noun, both orders):
   transfer = ⟨a_patch − a_A, a_B − a_A⟩ / |a_B − a_A|² summed over noises (1 = the full effect of switching
   prompt A → B). Variants: text tokens only (all layers), image tokens only (all layers), image tokens in one
   3-layer band, the whole prefix in one 3-layer band (only pairs whose texts have the same token count, so that
   positions line up).
6. **Interventions** (the inference-time edits B would call for): mute the noun tokens (attention bias −30),
   upweight them (bias log 4, log 16), mute all text; extrapolate the noun-induced change of the image tokens
   (α = 2, 4 around the mean over prompts). Measured by "aims at the named object" (1.).

Sanity (in the output): decoding is deterministic; the recording decoder equals the backend's denoise and
OpenPI's own sampler; full-prefix patch A→B reproduces prompt B exactly (transfer 1.00); noun token spans are
checked against the tokenizer's ids; projected object positions are drawn on the image (`grounding_check.png`).

## Decision rule

- Grounding accuracy near chance at every layer and image probe at chance → **A** (fix through data / the image).
- Grounding and probe clearly above chance, but muting the noun changes the aim of < 10 % of noises and
  upweighting it does not raise noun-following → **B is not enough either**; if upweighting / image extrapolation
  does raise noun-following (≥ +20 points over the base prompt) → **B, edit intermediate layers** (next: closed loop).
- Patching transfers most of the (small) effect but the aim does not follow the noun → **C**.

## Caveats

- Open loop on simulator states, 80 states × 4–5 nouns; the scripted path is not the policy's own trajectory.
- Attention share is not causal; the patching and muting give the causal part.
- pi0's prompt effect is small (`prompt_steering` D), so its transfer ratios are noisy; report the effect size next to them.
- Equal-token-count pairs for whole-prefix band patching may be few; the count is reported.

## Files

```
collect_states.py   simulator: scripted path, observations, object positions, camera projection -> states.npz
diagnose.py         GPU, one model: behaviour, attention, grounding, probe vectors, patching, interventions -> raw.npz
analyze.py          CPU: report/summary.md, summary.json, figures
run.sh              collect -> pi0, pi0.5 -> analyze
```
