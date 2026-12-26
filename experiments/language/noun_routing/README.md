# Where is the object noun lost between prompt and action?

**In short.** The noun never reaches the action directly: 91–95 % of its effect goes through the image tokens of a few late layers. pi0.5 ties the noun to the object it names, pi0 does not.

## Run

```bash
bash experiments/language/noun_routing/run.sh
```

## Question

`prompt_steering` D found that pi0 barely follows the object noun and pi0.5 follows it only for some objects. Before
choosing between an inference-time edit of the intermediate layers and retraining: where does the noun stop
mattering? (A) the vision-language prefix never ties the noun to the object; (B) the prefix has it but the action
expert does not read it; (C) it is read but does not turn the motion toward the object.

## Design

([DESIGN](DESIGN.md); open loop, no rollouts)
- pi0-LIBERO and pi0.5-LIBERO on the same 80 simulator states: libero_90 58 (5 objects) and 46 (4 objects), seeds
  100–109, 4 stages of a model-free scripted descent over the objects (`init`, 15 / 8 / 3 cm above their centroid).
  Prompts: the task's own sentence with each object's noun (`prompt_steering` D "own"); 16 shared noises.
- Behaviour: the object the first 10 predicted steps aim at (`prompt_steering` D metric). **Noun effect** = share of noises
  aiming at the named object minus the share aiming at it when another noun is named (0 = the noun does nothing).
- Attention recorded in every layer (an exact copy of OpenPI's attention that also returns the probabilities):
  action tokens → prefix token groups; noun tokens → camera patches of each object (positions projected into the
  image, checked in [grounding_check.png](../../../results/language/noun_routing/grounding_check.png)).
- **Patching**: decode prompt A with some of prompt B's prefix keys/values (text tokens only, image tokens only, or
  one band of 3 of the 18 layers). Transfer = share of the A → B change reproduced (1 = all).
- **Edits**: mute / upweight the noun tokens in the action expert's attention (logit bias −30, +log 4, +log 16);
  mute all text; move the image tokens' keys/values 2× or 4× as far from their mean over nouns ("image traces").
- Sanity: decoding deterministic (0.0), equal to the backend's denoise (0.0) and to OpenPI's sampler (≤ 0.008);
  patching the whole prefix reproduces prompt B exactly (0.0). Numerical floor: the same prompt with a batch-1
  prefix changes the actions by 0.008–0.03 (vs 1.4 / 0.4 between noises) and never the aim.

## Results

| | pi0-LIBERO | pi0.5-LIBERO |
|---|---:|---:|
| Noun effect on the aim, all states / hover and low stages | 0.03 / 0.02–0.07 | 0.09 / **0.12–0.15** |
| Action change from a noun swap vs from a noise swap (same prompt) | 2.18 vs 1.36 | 0.75 vs 0.42 |
| Action tokens' attention: images / BOS / noun / other text / own tokens | 0.53 / 0.12 / 0.003 / 0.014 / 0.33 | 0.36 / 0.30 / 0.016 / 0.072 / 0.25 |
| Noun tokens → named object's patches, best layer (chance 0.22) | 0.38 (L6), mean 0.23 | **0.69** (L13), mean 0.49 |
| Action tokens → named object's patches, best layer | 0.28 | **0.69** (L9) |
| Patching: image tokens only / text tokens only | **0.95** / 0.05 | **0.91** / 0.09 |
| Patching: image tokens of one 3-layer band (best band) | 0.74 (L15–17) | 0.65 (L12–14) |
| Patching: image tokens of layers 0–11 (any band) | ≤ 0.03 | ≤ 0.09 |

Edits, share of noises aiming at the named object (noun effect), hover_hi + hover_lo states; action change is the
median distance from the unedited decode over all states (noise swap = 1.36 / 0.42):

| Edit | pi0-LIBERO | action change | pi0.5-LIBERO | action change |
|---|---:|---:|---:|---:|
| none | 0.26 (0.05) | 0 | 0.33 (0.13) | 0 |
| mute the noun | 0.26 (0.04) | 0.14 | 0.33 (0.13) | 0.08 |
| noun ×16 | — (0.04, all states) | 0.37 | — (0.09, all states) | 0.29 |
| mute all text | — (0.02, all states) | 0.24 | — (0.10, all states) | 0.25 |
| image traces ×2 | 0.31 (0.11) | 1.23 | 0.44 (0.28) | 0.48 |
| image traces ×4 | 0.30 (0.09) | 4.31 | **0.61 (0.51)** | 3.64 |

<p><img src="../../../results/language/noun_routing/fig_patching.png" width="100%" alt="noun_routing patching and edits"></p>
<p><img src="../../../results/language/noun_routing/fig_grounding.png" width="100%" alt="noun_routing grounding per layer"></p>
<p>
<img src="../../../results/language/noun_routing/fig_maps_pi0.png" width="100%" alt="pi0 noun attention maps">
<img src="../../../results/language/noun_routing/fig_maps_pi05.png" width="100%" alt="pi0.5 noun attention maps">
</p>

*Bottom: the noun tokens' attention over the camera image, one state, each noun. pi0 looks at the same patches
whatever the noun; pi0.5 looks at the named object (soup, tomato sauce, ketchup, butter).*

## Conclusion

- **The action expert does not read the noun directly.** It gives the noun tokens 0.3–1.6 % of its attention;
  muting or upweighting them 16× leaves the aim unchanged. 91–95 % of what a noun swap does to the action arrives
  through the **image tokens**, which take the noun in inside the prefix (it is readable from them from layer 1 on)
  and pass it on only in the **last prefix layers** (pi0: 15–17, pi0.5: 12–14).
- **pi0: break A.** The noun reaches the image tokens and changes the action (more than a different noise does), but
  it is not tied to any object: the noun tokens attend to the same patches for every noun, grounding stays near
  chance at every layer, and no edit makes the aim follow. An inference-time edit has nothing to amplify; this needs
  data (scenes where the noun decides the target) or a target given through the image.
- **pi0.5: B, with the fix in the image tokens, not in the attention to the text.** pi0.5 ties the noun to the object
  (0.69 in both the prefix and the action expert), and amplifying the noun's trace in the image tokens raises
  noun-following at hover states from 0.33 to 0.44 (×2, action change ≈ one noise swap) and 0.61 (×4, action change
  ≈ 9 noise swaps, likely degraded). The decision rule's +20-point bar is met only at ×4.
- Next: closed loop with the ×2–×3 image-trace edit on pi0.5 (does it pick up the named object, ketchup included,
  without degrading the grasp?), and a check of the edited actions' smoothness.

## Caveats

Open loop; "aim" is the direction of the first 10 predicted steps, not a grasp; the image-trace edit is
taken around the mean over the scene's nouns, so it needs all candidate nouns (a deployable version would steer
toward one noun's trace); the noun probe is trivially perfect (the image tokens see the text tokens from layer 0)
and is not grounding; whole-prefix band patching only on pairs with equal token counts (240 of 560); this pi0.5
checkpoint's prompt carries no state string (12–13 text tokens, like pi0).

Files: [summary.md](../../../results/language/noun_routing/summary.md), [summary.json](../../../results/language/noun_routing/summary.json). Code: `experiments/language/noun_routing/`
(`collect_states.py`, `diagnose.py`, `analyze.py`, `run.sh`). Raw data (states, attention, patching) local in `runs/language/noun_routing/`.
