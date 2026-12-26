# Data

Nothing here is redistributed. All paths are the defaults; see [INSTALL.md](INSTALL.md) for changing them.

| Data | Where to get it | Where it goes | Needed by |
|---|---|---|---|
| LIBERO tasks and start states | installed with LIBERO | `.local/libero` | all LIBERO experiments |
| DROID, 100 episodes (RLDS) | `gs://gresearch/robotics/droid_100/1.0.0/` | `.local/data/droid_100_rlds/` | `policy_modes/noise_diversity`; its `frames.npz` is reused by `mode_commitment`, `droid_inversion` and `go_or_hold` |
| Push-T demonstrations | `bash scripts/setup.sh small` | `.local/data/pusht/extracted/` | `multimodal_policies/pusht` |
| D3IL Avoiding demonstrations | the data link in the [D3IL README](https://github.com/ALRhub/d3il); only the `avoiding` folder is needed | any folder, then convert (below) | `multimodal_policies/{avoiding,noise_skills,unreliable_commander,avoiding_pi05}` |
| LIBERO-10 demonstrations of the two-moka-pot task | LIBERO's dataset download, file `KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_demo.hdf5` | `.local/data/libero_10/` | `policy_modes/subtask_order` (`run_moka.sh`) |
| pi0.5 fine-tuned on Avoiding | Hugging Face, `yunfeixie/best-k-policy-checkpoints` (which one: [DESIGN](../experiments/multimodal_policies/avoiding_pi05/DESIGN.md)) | `.local/models/d3il/pi05_avoiding_bo1_s0_step7999/` | `multimodal_policies/avoiding_pi05` |

DROID is read without TensorFlow ([`rid/droid_data.py`](../rid/droid_data.py)). The Avoiding demonstrations are pickle files; the converter only accepts plain arrays:

```bash
source scripts/common.sh
small experiments.multimodal_policies.avoiding.convert_demos --src PATH/TO/avoiding/data
```

## Raw outputs

Runs write to `runs/<theme>/<experiment>/` (gitignored: arrays, logs, GIFs). The shareable part, `summary.md`, figures and JSON, is in `results/<theme>/<experiment>/` and is copied there with

```bash
bash scripts/export_results.sh runs/THEME/EXPERIMENT/report results/THEME/EXPERIMENT
```

The raw data of the original runs (about 12 GB) is not part of the repository. On a machine that has it, [`scripts/link_local_runs.sh`](../scripts/link_local_runs.sh) links it into `runs/`, and

```bash
source scripts/common.sh && python3 scripts/check_reports.py --jobs 6
```

re-runs 49 CPU analyses on it and compares every number with `results/`.
