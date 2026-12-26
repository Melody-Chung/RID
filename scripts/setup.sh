#!/usr/bin/env bash
# Download and install everything the pi0-LIBERO experiments need, into the
# layout defined by scripts/paths.sh. Safe to re-run: finished steps are skipped.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/paths.sh"

usage() {
  cat <<'EOF'
Usage: bash scripts/setup.sh [steps...]

Steps (default: tools openpi checkpoint libero):
  tools       install uv and Miniforge (conda) into $HOME if missing
  openpi      clone OpenPI to OPENPI_ROOT and build its uv .venv
  checkpoint  download pi0_libero weights (~12 GB) and link to PI0_CHECKPOINT
  libero      clone LIBERO (all suites incl. libero_90) to LIBERO_ROOT and create
              conda env LIBERO_CONDA_ENV. For LIBERO-PRO set LIBERO_URL.

More steps, only for the experiments that need them (docs/INSTALL.md):
  pi05        pi0.5-LIBERO weights
  droid       pi0-DROID and pi0.5-DROID weights
  base        pi0.5 base weights
  small       conda env for the small Push-T / Avoiding policies, and the Push-T data

Paths come from scripts/paths.sh (override in paths.local.sh).
Afterwards: bash scripts/paths.sh && bash scripts/launch.sh --check
EOF
}

OPENPI_URL="${OPENPI_URL:-https://github.com/Physical-Intelligence/openpi.git}"
LIBERO_URL="${LIBERO_URL:-https://github.com/Lifelong-Robot-Learning/LIBERO.git}"
ASSETS_URL="${ASSETS_URL:-gs://openpi-assets/checkpoints}"
CHECKPOINT_URL="${CHECKPOINT_URL:-$ASSETS_URL/pi0_libero}"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

step_tools() {
  say "Tools"
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  uv --version
  if ! command -v conda >/dev/null 2>&1 && [[ ! -x "$CONDA_HOME/bin/conda" ]]; then
    installer="$(mktemp --suffix=.sh)"
    curl -LsSf -o "$installer" \
      "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
    bash "$installer" -b -p "$CONDA_HOME"
    rm -f "$installer"
    "$CONDA_HOME/bin/conda" init bash >/dev/null
    echo "Miniforge installed to $CONDA_HOME (open a new shell to get conda on PATH)."
  fi
}

conda_bin() {
  if command -v conda >/dev/null 2>&1; then command -v conda
  elif [[ -x "$CONDA_HOME/bin/conda" ]]; then echo "$CONDA_HOME/bin/conda"
  else die "conda not found; run: bash scripts/setup.sh tools"; fi
}

step_openpi() {
  say "OpenPI -> $OPENPI_ROOT"
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null 2>&1 || die "uv not found; run: bash scripts/setup.sh tools"
  if [[ ! -d "$OPENPI_ROOT/.git" ]]; then
    mkdir -p "$(dirname "$OPENPI_ROOT")"
    GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules "$OPENPI_URL" "$OPENPI_ROOT"
  fi
  (cd "$OPENPI_ROOT" && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .)
  "$OPENPI_ROOT/.venv/bin/python" -c 'import jax; print("JAX", jax.__version__, jax.devices())'
}

fetch_checkpoint() {   # URL TARGET: download into the dependency cache, then link to the path the code reads
  say "$(basename "$1") checkpoint -> $2"
  if [[ -d "$2/params" && -d "$2/assets" ]]; then echo "Already present."; return; fi
  python="${OPENPI_PYTHON:-$OPENPI_ROOT/.venv/bin/python}"
  [[ -x "$python" ]] || die "OpenPI Python missing; run: bash scripts/setup.sh openpi"
  export OPENPI_DATA_HOME="$CACHE_DIR/openpi"
  downloaded="$("$python" -c 'import sys; from openpi.shared import download; print(download.maybe_download(sys.argv[1]))' "$1" | tail -n 1)"
  [[ -d "$downloaded/params" ]] || die "Download did not produce params/: $downloaded"
  [[ "$downloaded" -ef "$2" ]] && return
  mkdir -p "$(dirname "$2")"
  ln -sfn "$downloaded" "$2"
  echo "Linked $2 -> $downloaded"
}

step_checkpoint() { fetch_checkpoint "$CHECKPOINT_URL" "$PI0_CHECKPOINT"; }
step_pi05() { fetch_checkpoint "$ASSETS_URL/pi05_libero" "$PI05_CHECKPOINT"; }
step_droid() { for m in pi0_droid pi05_droid; do fetch_checkpoint "$ASSETS_URL/$m" "$DROID_CHECKPOINTS/$m"; done; }
step_base() { fetch_checkpoint "$ASSETS_URL/pi05_base" "$PI05_BASE_CHECKPOINT"; }

step_small() {
  say "Small policies: conda env pusht, Push-T data"
  conda="$(conda_bin)"
  if [[ ! -x "$SMALL_POLICY_PYTHON" ]]; then "$conda" create -y -n pusht python=3.11 pip; fi
  "$SMALL_POLICY_PYTHON" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
  "$SMALL_POLICY_PYTHON" -m pip install "gym-pusht==0.1.8" "numpy<2.3" "zarr<3" scipy matplotlib imageio shapely
  data="$DEPS_DIR/data/pusht"; mkdir -p "$data"
  [[ -f "$data/pusht.zip" ]] || curl -fsSL -o "$data/pusht.zip" https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
  [[ -d "$data/extracted" ]] || "$SMALL_POLICY_PYTHON" -I -m zipfile -e "$data/pusht.zip" "$data/extracted"
}

step_libero() {
  say "LIBERO -> $LIBERO_ROOT, conda env $LIBERO_CONDA_ENV"
  conda="$(conda_bin)"
  if [[ ! -d "$LIBERO_ROOT/.git" ]]; then
    mkdir -p "$(dirname "$LIBERO_ROOT")"
    git clone "$LIBERO_URL" "$LIBERO_ROOT"
  fi
  if ! "$conda" env list | awk '{print $1}' | grep -qx "$LIBERO_CONDA_ENV"; then
    "$conda" create -y -n "$LIBERO_CONDA_ENV" python=3.8
  fi
  pip=("$conda" run --no-capture-output -n "$LIBERO_CONDA_ENV" python -m pip)
  # OpenPI's pinned LIBERO client requirements (robosuite, mujoco, torch, ...).
  openpi_reqs="$OPENPI_ROOT/examples/libero/requirements.txt"
  [[ -f "$openpi_reqs" ]] || die "Run the openpi step first (needs its LIBERO requirements)"
  reqs=(-r "$openpi_reqs")
  if [[ -f "$LIBERO_ROOT/requirements.txt" ]]; then
    # LIBERO's own pins conflict with OpenPI's (e.g. robosuite 1.4.0 vs 1.4.1);
    # keep OpenPI's tested pins and add only packages it does not pin.
    pinned="$(sed -nE 's/^([A-Za-z0-9_.-]+)==.*/\1/p' "$openpi_reqs" | tr 'A-Z_' 'a-z-')"
    extra="$CACHE_DIR/libero-extra-requirements.txt"
    mkdir -p "$CACHE_DIR"
    while read -r line; do
      name="$(sed -E 's/[=<>~ ].*//' <<<"$line" | tr 'A-Z_' 'a-z-')"
      [[ -n "$name" ]] && ! grep -qx "$name" <<<"$pinned" && printf '%s\n' "$line"
    done <"$LIBERO_ROOT/requirements.txt" >"$extra" || true
    reqs+=(-r "$extra")
  fi
  "${pip[@]}" install "${reqs[@]}" \
    --extra-index-url https://download.pytorch.org/whl/cu113
  "${pip[@]}" install -e "$LIBERO_ROOT" imageio pillow pyyaml
}

steps=("$@")
(( ${#steps[@]} )) || steps=(tools openpi checkpoint libero)
for s in "${steps[@]}"; do
  case "$s" in
    tools|openpi|checkpoint|libero|pi05|droid|base|small) "step_$s" ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown step: $s (see --help)" ;;
  esac
done

say "Done"
bash "$ROOT/scripts/paths.sh"
