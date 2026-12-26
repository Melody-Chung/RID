#!/usr/bin/env bash
# Generic launcher for every experiment that runs pi0 / pi0.5 next to the LIBERO simulator.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/paths.sh"
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }
need_value() { [[ $# -ge 2 && -n "$2" ]] || die "Missing value for $1"; }
usage() {
  cat <<'EOF'
Usage: [PI0_EXPERIMENT_MODULE=module] bash scripts/launch.sh [launcher options] [experiment options]

Generic launcher for every LIBERO experiment. It resolves dependency paths
(scripts/paths.sh), sets the GPU/rendering environment, configures LIBERO inside
the output directory, then runs PI0_EXPERIMENT_MODULE with the OpenPI Python.
The module starts the LIBERO simulator as a separate process (LIBERO Python).
Default module: rid.probe (action edits -> inverted noise).
The run*.sh files under experiments/ wrap this launcher.

Launcher options:
  --gpu ID              CUDA device for pi0 (default: CUDA_VISIBLE_DEVICES or 0)
  --out PATH            New results directory (default: runs/probe/TIMESTAMP)
  --checkpoint PATH     Default: .local/models/pi0-libero
  --openpi-root PATH    Default: .local/openpi
  --python PATH         OpenPI Python (default: OPENPI_ROOT/.venv/bin/python)
  --sim-python PATH     LIBERO Python (default: conda env LIBERO_CONDA_ENV=libero)
  --libero-root PATH    LIBERO checkout (default: .local/libero)
  --dry-run             Print command and paths; do not load models or create files
  --check               Check imports, GPU and task assets; do not load weights
  --resume              Continue in an existing --out (for collectors that skip finished episodes)
  --analyze             Run analyze_probe after a probe collection (needs sklearn)
  -h, --help            Show this help

Probe options (rid.probe; other modules print their own --help
with: python -m <module> --help):
  --suite libero_goal --task-id 0
  --episodes 15 --max-states 50 --states-per-episode 4
  --seed 0 --batch 1 --num-steps 10 --exec-steps 10
  --fp-per-step 5 (FlowDAgger)  --unisteer-iters 16 (UniSteer)
  --directions=+x,-x,+y,-y,+z,-z --alphas 0.25,0.5
  --editors direct,inv:frs,inv:flowdagger,inv:unisteer
  --edit-mode offset   (or replace)
  --pad-mode keep_base (or zero; only for low-level inv:<method> editors)
  --save-videos 2
  --no-exec            Invert/reconstruct without simulator branch execution

Examples:
  bash scripts/launch.sh --check
  bash scripts/launch.sh --gpu 0 --episodes 1 --max-states 2 --save-videos 0

Path defaults live in scripts/paths.sh; per-machine overrides go in paths.local.sh
(see paths.local.sh.example) or the same-named environment variables.
Print resolved paths: bash scripts/paths.sh
EOF
}

openpi_root="$OPENPI_ROOT"
model_python="$OPENPI_PYTHON"
sim_python="$SIM_PYTHON"
libero_root="$LIBERO_ROOT"
checkpoint="$PI0_CHECKPOINT"
gpu="${CUDA_VISIBLE_DEVICES:-0}"
output="$ROOT/runs/probe/$(date +%Y%m%d-%H%M%S)"
dry_run=0
check=0
analyze=0
resume=0
experiment_module="${PI0_EXPERIMENT_MODULE:-rid.probe}"
extra=()
while (( $# )); do
  case "$1" in
    --gpu) need_value "$@"; gpu="$2"; shift 2 ;;
    --out) need_value "$@"; output="$2"; shift 2 ;;
    --checkpoint) need_value "$@"; checkpoint="$2"; shift 2 ;;
    --openpi-root) need_value "$@"; openpi_root="$2"; shift 2 ;;
    --python) need_value "$@"; model_python="$2"; shift 2 ;;
    --sim-python) need_value "$@"; sim_python="$2"; shift 2 ;;
    --libero-root) need_value "$@"; libero_root="$2"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    --check) check=1; shift ;;
    --analyze) analyze=1; shift ;;
    --resume) resume=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) extra+=("$1"); shift ;;
  esac
done

[[ -n "$model_python" ]] || model_python="$openpi_root/.venv/bin/python"
[[ -n "$sim_python" ]] || sim_python="$(resolve_sim_python)"

command -v "$model_python" >/dev/null 2>&1 || die "OpenPI Python missing: $model_python"
[[ -n "$sim_python" ]] && command -v "$sim_python" >/dev/null 2>&1 || die "LIBERO Python missing: ${sim_python:-<no conda>} (create conda env $LIBERO_CONDA_ENV or pass --sim-python)"
[[ -d "$checkpoint/params" && -d "$checkpoint/assets" ]] || die "Checkpoint needs params/ and assets/: $checkpoint (see bash scripts/paths.sh)"
[[ -d "$openpi_root/src/openpi" ]] || die "OpenPI source missing: $openpi_root (see bash scripts/paths.sh)"
[[ -d "$libero_root/libero/libero" ]] || die "LIBERO source missing: $libero_root (see bash scripts/paths.sh)"
# The child process needs an absolute executable even when --sim-python is a PATH command.
sim_python="$(command -v "$sim_python")"
export PYTHONPATH="$ROOT:$openpi_root/src:$openpi_root/packages/openpi-client/src:$libero_root${PYTHONPATH:+:$PYTHONPATH}"
export OPENPI_ROOT="$openpi_root"
export CUDA_VISIBLE_DEVICES="$gpu"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$CACHE_DIR/jax}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# Keep generated simulator config/cache in the requested run directory.
export LIBERO_CONFIG_PATH="$output/libero-config"
export NUMBA_CACHE_DIR="$output/numba-cache"
export MPLCONFIGDIR="$output/matplotlib-cache"
command=("$model_python" -u -m "$experiment_module"
         --sim-python "$sim_python" --checkpoint "$checkpoint" --out "$output" "${extra[@]}")
printf 'OpenPI Python: %s\nLIBERO Python: %s\nCheckpoint: %s\nGPU: %s\nOutput: %s\n' \
  "$model_python" "$sim_python" "$checkpoint" "$gpu" "$output"
printf '%q ' "${command[@]}"; printf '\n'
if (( dry_run )); then exit 0; fi

# Parse all experiment arguments before creating output files or loading weights.
"$model_python" -c 'import importlib, sys; importlib.import_module(sys.argv[1]).parse_args(sys.argv[2:])' "$experiment_module" \
  --sim-python "$sim_python" --checkpoint "$checkpoint" --out "$output" "${extra[@]}"
(( resume )) || [[ ! -e "$output" ]] || die "Output already exists: $output; choose a new --out"
mkdir -p "$output"
"$sim_python" "$ROOT/scripts/configure_libero.py" "$libero_root" --config-dir "$LIBERO_CONFIG_PATH"

if (( check )); then
  "$model_python" -c 'from openpi.training import config; import jax; print("Model config:", config.get_config("pi0_libero").name); print("JAX devices:", jax.devices()); assert any(d.platform == "gpu" for d in jax.devices()), "No JAX GPU available"'
  "$sim_python" - "$experiment_module" --sim-python "$sim_python" --checkpoint "$checkpoint" --out "$output" "${extra[@]}" <<'PY'
import sys
import importlib
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from pathlib import Path
a = importlib.import_module(sys.argv[1]).parse_args(sys.argv[2:])
s = benchmark.get_benchmark_dict()[a.suite]()
assert Path(s.get_task_bddl_file_path(a.task_id)).is_file()
states = s.get_task_init_states(a.task_id)
print('LIBERO task:', s.get_task(a.task_id).name, 'init states:', len(states))
PY
  printf 'Preflight passed; no weights loaded. Check output: %s\n' "$output"
  exit 0
fi
if (( analyze )); then
  "$model_python" -c 'import sklearn, matplotlib' || die '--analyze requires scikit-learn and matplotlib in the OpenPI environment'
fi
"${command[@]}" 2>&1 | tee -a "$output/experiment.log"
if (( analyze )); then
  "$model_python" -m rid.analyze_probe "$output/probe.npz" 2>&1 | tee "$output/analysis.log"
fi
printf 'Results: %s/%s\n' "$output" "${PI0_RESULT_FILE:-probe.npz}"
