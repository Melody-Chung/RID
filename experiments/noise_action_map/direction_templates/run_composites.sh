#!/usr/bin/env bash
# direction_templates (composites): composite actions (e.g. right-up = +x+z) -> inverted noise; relation to the element noises.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/direction_templates/composites}"
METHOD="${METHOD:-flowdagger}"
SUITE="${SUITE:-libero_goal}"
TASK_ID="${TASK_ID:-0}"
DIRECTIONS="${DIRECTIONS:-+x,-x,+y,+z,-z,+g,+x+z,-x+z,+x-z,+x+y,+y+z,+z+g}"
ALPHAS="${ALPHAS:-0.25}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [EXP_DIR=runs/noise_action_map/direction_templates/composites] [METHOD=flowdagger|frs|unisteer] [DIRECTIONS=...] [ALPHAS=0.25]
       bash experiments/noise_action_map/direction_templates/run_composites.sh [options]

Element actions and composites built by ADDING element offsets (+x+z = +x and +z, each by
alpha) are probed at the same states. Report: cos(dz_ab, dz_a + dz_b) vs an unrelated
control, relative error, least-squares weights, per-state and for state-averaged
templates, the same at action level, and a PCA plane with composites and summed elements.
Outputs: $EXP_DIR/probe, $EXP_DIR/analysis (summary.md, composites.json, PNGs),
         $EXP_DIR/project3d (3-D views: composite vs element-sum parallelograms)
USAGE
exit 0; fi
launch rid.probe --out "$EXP_DIR/probe" \
  --suite "$SUITE" --task-id "$TASK_ID" --episodes 15 --max-states 50 \
  --directions="$DIRECTIONS" --alphas "$ALPHAS" --editors "direct,inv:$METHOD" "$@"
if has_flag --dry-run "$@" || has_flag --check "$@"; then exit 0; fi
analyze experiments.noise_action_map.direction_templates.analyze_composites "$EXP_DIR/probe/probe.npz" --out "$EXP_DIR/analysis" --dims act
analyze experiments.noise_action_map.direction_templates.project_composites "$EXP_DIR/probe/probe.npz" --out "$EXP_DIR/project3d" \
  --method "inv:$METHOD"
