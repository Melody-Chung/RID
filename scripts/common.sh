# Sourced by experiments/*/*/run*.sh: sets ROOT, loads the dependency paths and gives four ways to start a module.
#   launch  MODULE --out DIR [args]   pi0 / pi0.5 on the GPU with the LIBERO simulator (scripts/launch.sh)
#   policy  MODULE [args]             pi0 / pi0.5 on the GPU, saved observations only (no simulator)
#   small   MODULE [args]             small PyTorch policies (Push-T, D3IL Avoiding)
#   analyze MODULE [args]             CPU analysis, no model weights
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/paths.sh"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export DEPS_DIR CACHE_DIR OPENPI_ROOT D3IL_PY SMALL_POLICY_PYTHON PI0_CHECKPOINT PI05_CHECKPOINT PI05_AVOIDING_CHECKPOINT DROID_CHECKPOINTS   # read by rid/deps.py
export MPLCONFIGDIR="${MPLCONFIGDIR:-$CACHE_DIR/matplotlib}"
MAPPER="rid/assets/pi0_libero_mapper.json"      # constants of the noise mapper, read from the direction_templates probe

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }
model_python() { printf '%s\n' "${OPENPI_PYTHON:-$OPENPI_ROOT/.venv/bin/python}"; }

launch() { local module="$1"; shift; PI0_EXPERIMENT_MODULE="$module" bash "$ROOT/scripts/launch.sh" "$@"; }

policy() {
  OPENPI_DATA_HOME="$CACHE_DIR/openpi" JAX_COMPILATION_CACHE_DIR="$CACHE_DIR/jax" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    "$(model_python)" -u -m "$@"
}

small() { [[ -x "$SMALL_POLICY_PYTHON" ]] || die "Small-policy Python missing: $SMALL_POLICY_PYTHON"; "$SMALL_POLICY_PYTHON" -u -m "$@"; }

analyze() {
  local python="${ANALYSIS_PYTHON:-$(model_python)}"
  [[ -x "$python" ]] || die "Analysis Python missing: $python (set ANALYSIS_PYTHON)"
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu "$python" -m "$@"
}

# small-policy analyses need the simulator geometry of their own environment
small_cpu() { CUDA_VISIBLE_DEVICES= small "$@"; }

# has_flag FLAG ARGS...: true when FLAG appears in ARGS (to honour --dry-run / --check).
has_flag() { local f="$1" a; shift; for a in "$@"; do [[ "$a" == "$f" ]] && return 0; done; return 1; }

# gpu_args ARGS...: print "--gpu ID" if ARGS contain it, for follow-up launches.
gpu_args() {
  while (( $# )); do
    if [[ "$1" == --gpu && $# -ge 2 ]]; then printf -- '--gpu\n%s\n' "$2"; return; fi
    shift
  done
}
