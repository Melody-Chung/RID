# Installation

Linux with one NVIDIA GPU. Everything here was run on a 16 GB card (RTX 5060 Ti). Dependencies go to `.local/` (gitignored); every path can be changed in one place, [`scripts/paths.sh`](../scripts/paths.sh),
by environment variables or by a `paths.local.sh` (copy [`paths.local.sh.example`](../paths.local.sh.example)).

## 1. OpenPI, LIBERO and pi0-LIBERO: enough for most experiments

```bash
bash scripts/setup.sh              # uv and conda if missing, OpenPI, pi0-LIBERO weights (about 12 GB), LIBERO
bash scripts/paths.sh              # every line should say ok
bash scripts/launch.sh --check     # GPU, packages and task files; loads no weights
```

The policy (JAX) and the simulator (Python 3.8) live in two environments and talk through a pipe, so nothing has to be installed twice.

## 2. Extra parts, only for the experiments that need them

| Command | Installs | Needed by |
|---|---|---|
| `bash scripts/setup.sh pi05` | pi0.5-LIBERO | `mapper_vs_frs/frs_vs_residual`, `language`, `policy_modes/{variance_share,subtask_order}` |
| `bash scripts/setup.sh droid` | pi0-DROID, pi0.5-DROID | `policy_modes/{noise_diversity,mode_commitment}`, `noise_action_map/droid_inversion`, `gripper_commands/go_or_hold` |
| `bash scripts/setup.sh base` | pi0.5 base | `policy_modes/noise_diversity` (`run_base.sh`) |
| `bash scripts/setup.sh small` | conda env `pusht` (PyTorch, gym-pusht) and the Push-T data | `multimodal_policies/{pusht,avoiding,noise_skills,unreliable_commander}` |

**D3IL simulator** (Avoiding experiments): clone [ALRhub/d3il](https://github.com/ALRhub/d3il) to `.local/d3il` and follow its README to create a conda env named `d3il` (we used mujoco 2.3.2, pin 2.7.0, gym 0.21, numpy 1.26).
Other locations: `D3IL_ROOT` and `D3IL_PY`.

**pi0.5 fine-tuned on Avoiding** (`multimodal_policies/avoiding_pi05`): a third-party checkpoint, see [DATA.md](DATA.md).

## 3. Login for the live planner

Only `planner_steering/vlm_planner`, `language/prompt_steering`, `gripper_commands/{vlm_command,go_or_hold}` and `multimodal_policies/unreliable_commander` call a vision-language model. They run the `codex` command-line tool with your own login; no key is stored
in this repository. `vlm_planner` can also use an API key (`--planner openai`, environment variable `OPENAI_API_KEY`). Model names are arguments, and the models used for the reported numbers are named in each report. A hosted model can change, so a re-run will not repeat these episodes exactly.

## Notes

- The launchers set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. With preallocation the simulator and the policy together can exhaust a 16 GB card.
- On a new machine the first run of a policy takes a few minutes longer: JAX compiles, then caches in `.local/cache`.
