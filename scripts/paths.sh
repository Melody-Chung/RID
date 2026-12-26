# Single source of truth for local dependency paths. Sourced by the launchers;
# run it directly (bash scripts/paths.sh) to print the resolved paths.
#
# Default layout (all gitignored):
#   .local/openpi/            OpenPI checkout with its uv .venv
#   .local/libero/            LIBERO(-PRO) checkout
#   .local/models/pi0-libero/ checkpoint with params/ and assets/ (pi05-libero, pi05-base likewise)
#   .local/cache/             JAX compilation cache
#   conda env "libero"        simulator Python
#
# Precedence: launcher flag > environment variable > paths.local.sh > default.
# Copy paths.local.sh.example to paths.local.sh for per-machine settings.

PATHS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PATHS_ROOT/paths.local.sh" ]]; then
  # shellcheck source=/dev/null
  source "$PATHS_ROOT/paths.local.sh"
fi

: "${DEPS_DIR:=$PATHS_ROOT/.local}"
: "${OPENPI_ROOT:=$DEPS_DIR/openpi}"
: "${OPENPI_PYTHON:=}"           # empty: OPENPI_ROOT/.venv/bin/python
: "${LIBERO_ROOT:=$DEPS_DIR/libero}"
: "${LIBERO_CONDA_ENV:=libero}"
: "${CONDA_HOME:=$HOME/miniforge3}"  # used when conda is not on PATH
: "${SIM_PYTHON:=}"              # empty: python of conda env LIBERO_CONDA_ENV
: "${PI0_CHECKPOINT:=$DEPS_DIR/models/pi0-libero}"
: "${PI05_CHECKPOINT:=$DEPS_DIR/models/pi05-libero}"
: "${PI05_BASE_CHECKPOINT:=$DEPS_DIR/models/pi05-base}"
: "${CACHE_DIR:=$DEPS_DIR/cache}"
: "${DROID_CHECKPOINTS:=$CACHE_DIR/openpi/openpi-assets/checkpoints}"   # holds pi0_droid/ and pi05_droid/
: "${PI05_AVOIDING_CHECKPOINT:=$DEPS_DIR/models/d3il/pi05_avoiding_bo1_s0_step7999}"
: "${SMALL_POLICY_PYTHON:=$CONDA_HOME/envs/pusht/bin/python}"            # torch + gym-pusht: small policies on Push-T and Avoiding
: "${D3IL_PY:=$CONDA_HOME/envs/d3il/bin/python}"                         # D3IL simulator worker

# Print the simulator interpreter: SIM_PYTHON, else the LIBERO conda env.
resolve_sim_python() {
  if [[ -n "$SIM_PYTHON" ]]; then
    printf '%s\n' "$SIM_PYTHON"
  elif [[ "${CONDA_DEFAULT_ENV:-}" == "$LIBERO_CONDA_ENV" && -x "${CONDA_PREFIX:-}/bin/python" ]]; then
    printf '%s\n' "$CONDA_PREFIX/bin/python"
  elif command -v conda >/dev/null 2>&1; then
    printf '%s\n' "$(conda info --base)/envs/$LIBERO_CONDA_ENV/bin/python"
  elif [[ -x "$CONDA_HOME/bin/conda" ]]; then
    printf '%s\n' "$CONDA_HOME/envs/$LIBERO_CONDA_ENV/bin/python"
  fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  set -u
  status() { [[ -e "$1" ]] && printf 'ok     ' || printf 'MISSING'; }
  openpi_python="${OPENPI_PYTHON:-$OPENPI_ROOT/.venv/bin/python}"
  sim_python="$(resolve_sim_python)"
  printf '%s  %-16s %s\n' \
    "$(status "$OPENPI_ROOT/src/openpi")" OPENPI_ROOT "$OPENPI_ROOT" \
    "$(status "$openpi_python")" OPENPI_PYTHON "$openpi_python" \
    "$(status "$LIBERO_ROOT/libero/libero")" LIBERO_ROOT "$LIBERO_ROOT" \
    "$(status "${sim_python:-/nonexistent}")" SIM_PYTHON "${sim_python:-<conda not found>}" \
    "$(status "$PI0_CHECKPOINT/params")" PI0_CHECKPOINT "$PI0_CHECKPOINT" \
    "$(status "$PI05_CHECKPOINT/params")" PI05_CHECKPOINT "$PI05_CHECKPOINT" \
    "$(status "$PI05_BASE_CHECKPOINT/params")" PI05_BASE "$PI05_BASE_CHECKPOINT" \
    "$(status "$DROID_CHECKPOINTS/pi0_droid/params")" pi0_droid "$DROID_CHECKPOINTS/pi0_droid" \
    "$(status "$DROID_CHECKPOINTS/pi05_droid/params")" pi05_droid "$DROID_CHECKPOINTS/pi05_droid" \
    "$(status "$PI05_AVOIDING_CHECKPOINT/params")" PI05_AVOIDING "$PI05_AVOIDING_CHECKPOINT" \
    "$(status "$SMALL_POLICY_PYTHON")" SMALL_POLICY_PY "$SMALL_POLICY_PYTHON" \
    "$(status "$D3IL_PY")" D3IL_PY "$D3IL_PY" \
    "       " CACHE_DIR "$CACHE_DIR"
fi
