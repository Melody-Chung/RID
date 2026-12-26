# RID: Noise Steering Is a Residual In Disguise

**Cheng-Fang Chung, Bo-Yu Lien, Yu-Tung Lo, Li-Chen Wang** · National Taiwan University · Robot Perception and Learning, 115-1

[Project page](https://melody-chung.github.io/noise-steering/) · [Installation](docs/INSTALL.md) · [Data](docs/DATA.md) · [Experiment index](docs/EXPERIMENT_INDEX.md)

A flow-matching vision-language-action model (VLA) turns random noise into robot actions. Push the noise and the robot moves differently, with the weights untouched. **When does that beat adding the same offset to the action?**
This repository holds the code, the reports and the figures of all experiments behind that question, on frozen pi0 and pi0.5 (LIBERO, DROID) and on small flow policies (Push-T, D3IL Avoiding).

<p align="center"><img src="docs/media/unseen_task.gif" width="100%" alt="pi0 alone, a VLM steering through the noise, and the same VLM steering through the action"></p>
<p align="center"><sub>Unseen task, “put the alphabet soup in the basket”, one of 50 start states. A vision-language model sends short commands on top of pi0's own motion.</sub></p>

## Findings

1. **After fine-tuning, the noise acts like an action offset.** Noise dimension *d* moves action dimension *d* (84–90 % of the response), pushes add up, and the map holds on unseen tasks, near contact and in changed scenes.
   Ordinary noise decides only 1–2 % of the action on trained tasks. → [noise_action_map](experiments/noise_action_map), [policy_modes](experiments/policy_modes)
2. **So no inversion is needed.** A mapper from offset to noise does as well as Flow Reversal Steering, and so does a plain residual of the same strength. → [mapper_vs_frs](experiments/mapper_vs_frs)
3. **With a VLM in command the two routes tie** on unseen tasks: 95 and 94 of 100, against 11 for pi0 alone. → [planner_steering](experiments/planner_steering)
4. **The noise is gentler, the offset is more obedient.** Through the noise, a “close gripper” sent too early does less harm and a changed route collides less often; the offset wins when the timing is right or the route has to change.
   → [gripper_commands](experiments/gripper_commands), [multimodal_policies](experiments/multimodal_policies)

| Success, same commands and start states for every method | Policy alone | FRS, the paper's setting | **Noise mapper** | Residual |
|---|---:|---:|---:|---:|
| 12 unseen tasks, direction commands from a script, pi0.5-LIBERO (n = 120) | 0.03 | 0.35 | **0.43** | 0.36 |
| Lift an object the prompt does not name, pi0-LIBERO (n = 30) | 0.10 | 0.87 | **0.90** | 0.77 |
| 2 unseen tasks, live VLM, pi0-LIBERO (n = 100) | 0.11 | – | **0.95** | 0.94 |

The differences between the steered columns are not significant (for example mapper against FRS on the 12 tasks: p = 0.10).

<p align="center"><img src="results/noise_action_map/direction_templates/elements/project_translation/01_pca2d.png" width="75%" alt="PCA of the noise changes found for six translation directions"></p>
<p align="center"><sub>The noise change that produces a push along ±x, ±y, ±z, at 50 states and two strengths each (PCA). Every direction has its own place, whatever the state.</sub></p>

## Installation

```bash
bash scripts/setup.sh              # OpenPI, LIBERO, pi0-LIBERO weights (about 12 GB)
bash scripts/paths.sh              # every line should say ok
bash scripts/launch.sh --check     # GPU, packages, task files
```

Other models, simulators and data are only needed for some experiments: [docs/INSTALL.md](docs/INSTALL.md), [docs/DATA.md](docs/DATA.md).

## Quick start

```bash
# Success rate of the frozen policy on an unseen task
bash experiments/noise_action_map/baseline/run.sh --suite libero_90 --task-ids 46 --episodes 2 --max-t 300

# Push the policy in 14 directions and look at them in the noise
bash experiments/noise_action_map/direction_templates/run_elements.sh
```

The noise mapper on its own, from a text command to a change of the noise:

```python
import json

from rid.mapper import NoiseMapper, parse_segment

calib = json.load(open("rid/assets/pi0_libero_mapper.json"))
mapper = NoiseMapper(calib, H=50, D=32)                         # chunk length and noise width of pi0
segment, units, _ = mapper.plan(parse_segment("dx+3cm dz-1cm 8step"))
dz = mapper.delta(segment, units)                               # (50, 32): add it to the noise, then denoise as usual
```

## Experiments

Seven themes. Each theme has a README with the merged results, and each experiment has a README (question, design, results, conclusion, caveats). Most also keep the plan written before the run (`DESIGN.md`).

| Theme | Question | Experiments |
|---|---|---|
| [noise_action_map](experiments/noise_action_map) | What does a push of the noise do to the action? | [baseline](experiments/noise_action_map/baseline), [flow_inversion](experiments/noise_action_map/flow_inversion), [direction_templates](experiments/noise_action_map/direction_templates), [template_transfer](experiments/noise_action_map/template_transfer), [chunk_horizon](experiments/noise_action_map/chunk_horizon), [row_profile](experiments/noise_action_map/row_profile), [jacobian](experiments/noise_action_map/jacobian), [scene_change](experiments/noise_action_map/scene_change), [droid_inversion](experiments/noise_action_map/droid_inversion) |
| [policy_modes](experiments/policy_modes) | Which choices are left in the noise? | [primitives](experiments/policy_modes/primitives), [noise_diversity](experiments/policy_modes/noise_diversity), [variance_share](experiments/policy_modes/variance_share), [subtask_order](experiments/policy_modes/subtask_order), [mode_commitment](experiments/policy_modes/mode_commitment) |
| [language](experiments/language) | Can words choose the behaviour instead? | [prompt_steering](experiments/language/prompt_steering), [grasp_words](experiments/language/grasp_words), [noun_routing](experiments/language/noun_routing) |
| [planner_steering](experiments/planner_steering) | A planner steers the frozen policy | [vlm_planner](experiments/planner_steering/vlm_planner), [truncated_noise](experiments/planner_steering/truncated_noise), [oracle_selection](experiments/planner_steering/oracle_selection) |
| [mapper_vs_frs](experiments/mapper_vs_frs) | Noise mapper, flow reversal steering and residuals | [frs_vs_residual](experiments/mapper_vs_frs/frs_vs_residual), [retarget_rl](experiments/mapper_vs_frs/retarget_rl), [hybrid_gripper](experiments/mapper_vs_frs/hybrid_gripper), [direction_only](experiments/mapper_vs_frs/direction_only) |
| [gripper_commands](experiments/gripper_commands) | Gripper and timing: when is the noise the better place? | [decision_points](experiments/gripper_commands/decision_points), [scripted_command](experiments/gripper_commands/scripted_command), [vlm_command](experiments/gripper_commands/vlm_command), [go_or_hold](experiments/gripper_commands/go_or_hold) |
| [multimodal_policies](experiments/multimodal_policies) | Policies whose data really has several ways | [pusht](experiments/multimodal_policies/pusht), [avoiding](experiments/multimodal_policies/avoiding), [noise_skills](experiments/multimodal_policies/noise_skills), [unreliable_commander](experiments/multimodal_policies/unreliable_commander), [avoiding_pi05](experiments/multimodal_policies/avoiding_pi05) |

Where a README quotes a preset rule, the rule was written down before the run. Parts that were stopped, not run or not confirmed say so where they appear.

## Repository layout

```text
rid/                 shared library: policy backend and inversions, noise mapper, simulator workers, metrics
experiments/         <theme>/<experiment>/  README.md, DESIGN.md, run*.sh, collection and analysis code
results/             <theme>/<experiment>/  reports, figures, JSON (what the READMEs show)
scripts/             setup, dependency paths, launcher, report check
tests/               unit tests
docs/                installation, data, index of the original experiment numbers
runs/, .local/       raw outputs and dependencies (gitignored)
```

## Reproducing

- Every `run*.sh` runs one experiment from collection to report and starts with a comment on what it does. The LIBERO probes accept `--dry-run`. Most collectors refuse to overwrite existing output; give a second run its own folder.
- Unit tests: `source scripts/common.sh && analyze unittest discover tests`
- With the raw data at hand, `scripts/check_reports.py` re-runs the CPU analyses and compares every number with `results/` ([docs/DATA.md](docs/DATA.md#raw-outputs)).

## Built on

[OpenPI](https://github.com/Physical-Intelligence/openpi) (pi0, pi0.5), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [DROID](https://droid-dataset.github.io), [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (Push-T data),
[D3IL](https://github.com/ALRhub/d3il). The compared methods are re-implemented from their papers or public code: FRS ([arXiv 2606.13675](https://arxiv.org/abs/2606.13675)), FlowDAgger ([project page](https://microsoft.github.io/FlowDAgger)),
UniSteer ([arXiv 2605.10821](https://arxiv.org/abs/2605.10821)), and DSRL (reinforcement learning on the noise).

## License

MIT, see [LICENSE](LICENSE). Two pieces come from other projects and keep their own notices ([licenses/](licenses)): `scripts/configure_libero.py` from FlowDAgger (Microsoft, MIT),
and the attention class in `experiments/language/noun_routing/diagnose.py`, modified from OpenPI (Big Vision Authors, Apache 2.0). Models, simulators and data have their own licenses.

## Citation

```bibtex
@misc{rid,
  title  = {RID: Noise Steering Is a Residual In Disguise},
  author = {Chung, Cheng-Fang and Lien, Bo-Yu and Lo, Yu-Tung and Wang, Li-Chen},
  note   = {Course project, Robot Perception and Learning 115-1, National Taiwan University},
  year   = {2026}
}
```
