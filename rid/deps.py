"""Where models, data sets and simulators live. scripts/paths.sh sets the same variables; the defaults are its standard layout."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = Path(os.environ.get("DEPS_DIR") or ROOT / ".local")
CACHE = Path(os.environ.get("CACHE_DIR") or DEPS / "cache")
DATA = DEPS / "data"
PI0_LIBERO = Path(os.environ.get("PI0_CHECKPOINT") or DEPS / "models/pi0-libero")
PI05_LIBERO = Path(os.environ.get("PI05_CHECKPOINT") or DEPS / "models/pi05-libero")
PI05_AVOIDING = Path(os.environ.get("PI05_AVOIDING_CHECKPOINT") or DEPS / "models/d3il/pi05_avoiding_bo1_s0_step7999")
DROID = Path(os.environ.get("DROID_CHECKPOINTS") or CACHE / "openpi/openpi-assets/checkpoints")
D3IL = Path(os.environ.get("D3IL_ROOT") or DEPS / "d3il")
