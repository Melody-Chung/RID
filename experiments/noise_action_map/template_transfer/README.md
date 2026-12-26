# Steering with a template instead of an inversion

**In short.** Adding a stored template to fresh noise moves the hand as asked, also on an unseen task, and pushing only the matching noise dimension works as well. Held over a whole episode, a fixed push is unreliable and does not raise success (n = 3).

## Run

```bash
bash experiments/noise_action_map/template_transfer/run_open_loop.sh       # one chunk, seen and unseen task
bash experiments/noise_action_map/template_transfer/run_closed_loop.sh     # whole episodes
```

Needs the probe of [direction_templates](../direction_templates) (`run_elements.sh`).

## One chunk, open loop

### Question

If the `direction_templates` direction template is added to fresh random noise (`z = z_base + template`) without any
inversion, does pi0 move that way?

### Design

- Templates: `mean(z_dir − z_none)` over the `direction_templates` probe's training episodes (init 0–12), one per direction and α,
  then frozen.
- Test: held-out init 13–25, 50 states × 14 directions × 2 α × 5 arms = 7000 cases; **no inversion at test time**.
- Arms: baseline, direct, transfer, shuffled, random. Also **action align cos**: cosine between the mean
  executed-step action change and the requested 7-D direction.
- (a) same task; (b) unseen task (libero_90 0).
- **Naive** (`naive_same_task/`): no template, push only the noise dims matching the requested action dims,
  scaled to the template's norm; 24 states, 6 episodes.

### Results

(α = 0.25)

| Arm | Same task: hit | Displacement / direct | Align cos | Unseen: hit | Displacement / direct | Align cos |
|---|---:|---:|---:|---:|---:|---:|
| direct | 92.9% | 1.00 | 0.91 | 91.1% | 1.00 | 0.95 |
| transfer | 92.6% | **1.08** | 0.91 | 91.9% | **1.17** | 0.89 |
| shuffled | 2.1% | −0.04 | 0.00 | 2.3% | — | −0.02 |
| random | 13.6% | 0.00 | 0.01 | 13.0% | 0.00 | 0.01 |
| naive (same task) | 92.6% | 0.86 | **0.96** | — | — | — |

- The hit-rate ceiling is ~92.9% (= 13/14) because `-g` is a no-op. Transfer hits 100% on all 12 translation /
  rotation directions and 96% on +g; per-direction align cos is 0.97–1.00.
- At α = 0.5 the unseen-task displacement reaches **1.29** of direct: the overshoot grows.

### Conclusion

Direction templates **work on new states without inversion**, including on the unseen task,
though they overshoot. The naive push matches the hit rate with an even higher align cos: **the simple rule
"noise dim d ≈ action dim d" is enough, and inversion is not required**.

<p>
<img src="../../../results/noise_action_map/template_transfer/open_loop/same_task/01_transfer_control.png" width="49%" alt="template_transfer same task">
<img src="../../../results/noise_action_map/template_transfer/open_loop/unseen_task/01_transfer_control.png" width="49%" alt="template_transfer unseen task">
</p>

*Transfer against the controls. Left: same task. Right: unseen task (libero_90 0).*

<p>
<img src="../../../results/noise_action_map/template_transfer/open_loop/same_task/02_direction_confusion.png" width="49%" alt="template_transfer direction confusion">
<img src="../../../results/noise_action_map/template_transfer/open_loop/naive_same_task/01_transfer_control.png" width="49%" alt="template_transfer naive">
</p>

*Left: direction confusion matrix on the same task. Right: the same-task comparison including the naive arm.*

Files: [same_task](../../../results/noise_action_map/template_transfer/open_loop/same_task/summary.md), [unseen_task](../../../results/noise_action_map/template_transfer/open_loop/unseen_task/summary.md), [naive_same_task](../../../results/noise_action_map/template_transfer/open_loop/naive_same_task/summary.md)

## Whole episodes, closed loop

### Question

In closed loop (re-planning every 10 steps), does adding the same direction template at every
re-plan keep pushing the hand that way? Is the task still completed?

### Design

Templates from `direction_templates` (seen task), applied to the unseen tasks libero_90 0 (close the drawer) and 46
(soup can into the basket). Directions ±y, α = 0.25, template added for t ∈ [0, 300), 3 episodes per arm
(seeds 100–102). Arms: baseline, direct, transfer, naive. Measures total displacement along the asked axis,
early / late speed and the speed profile within a chunk.

### Results

| Task | Direction | Baseline | Direct | Naive | Transfer |
|---|---|---:|---:|---:|---:|
| libero_90 0 | +y total displacement | −16.8 cm | 61.2 cm | 45.4 cm | 28.2 cm |
| libero_90 0 | −y total displacement | 16.8 cm | 20.6 cm | 19.4 cm | 25.8 cm |
| libero_90 46 | +y total displacement | 1.7 cm | −6.5 cm | 17.2 cm | 3.8 cm |
| libero_90 46 | −y total displacement | −1.7 cm | 70.6 cm | 52.9 cm | 62.7 cm |

- Success: libero_90 0 is 0/3 for every arm (baseline is 0% anyway). libero_90 46: baseline 1/3, transfer +y 1/3,
  all other arms 0/3.
- libero_90 46, −y: transfer keeps a steady speed within each chunk (~0.19–0.26 cm/step), close to direct.
- libero_90 0, +y: transfer's speed decays to below 0 within each chunk, and the hand drifts back late in the
  episode (late/early = −1.4).

### Conclusion

The template keeps pushing the hand in closed loop (clearly for −y), but the effect is asymmetric:
+y is unstable on both tasks, and even direct cannot push +y on libero_90 46. No success gain so far. With 3
episodes per arm this is only indicative. GIFs are local in `runs/noise_action_map/template_transfer/closed_loop/<task>/`.

<p>
<img src="../../../results/noise_action_map/template_transfer/closed_loop/libero_90_0/01_trajectories.png" width="49%" alt="template_transfer (closed loop) libero_90_0 trajectories">
<img src="../../../results/noise_action_map/template_transfer/closed_loop/libero_90_46/01_trajectories.png" width="49%" alt="template_transfer (closed loop) libero_90_46 trajectories">
</p>

*Top row of each figure: hand position along the asked axis over time for +y / −y (grey lines = re-plans);
bottom row: top-view (x, y) trajectories; one line per episode. Left: libero_90 0. Right: libero_90 46, where for
−y direct / transfer / naive all keep pushing the same way, while for +y most runs stall at −5 to −10 cm.*

Files: [libero_90_0](../../../results/noise_action_map/template_transfer/closed_loop/libero_90_0/summary.md), [libero_90_46](../../../results/noise_action_map/template_transfer/closed_loop/libero_90_46/summary.md)
