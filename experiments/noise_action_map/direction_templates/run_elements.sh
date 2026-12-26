#!/usr/bin/env bash
# direction_templates: element actions (dx dy dz rx ry rz gripper) -> inverted noise -> dz = z_c - z_none -> PCA.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/direction_templates/elements}"
METHOD="${METHOD:-flowdagger}"
SUITE="${SUITE:-libero_goal}"
TASK_ID="${TASK_ID:-0}"
DIRECTIONS="${DIRECTIONS:-+x,-x,+y,-y,+z,-z,+rx,-rx,+ry,-ry,+rz,-rz,+g,-g}"
ALPHAS="${ALPHAS:-0.25,0.5}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [EXP_DIR=runs/noise_action_map/direction_templates/elements] [METHOD=flowdagger|frs|unisteer] [SUITE=libero_goal] [TASK_ID=0]
       [DIRECTIONS=+x,...,-g] [ALPHAS=0.25,0.5] bash experiments/noise_action_map/direction_templates/run_elements.sh [options]

At each probed state, offsets one action dim of the policy's chunk on every row
(dx dy dz rx ry rz by +-alpha; gripper set to close (+g) or open (-g)), executes it
directly and through METHOD's inversion, and stores the inverted noise.
dz_c = z_c - z_none (same state, same method), then PCA / cross-state cosine /
held-out classification / per-dim heatmap. Also the source templates for template_transfer.
Outputs: $EXP_DIR/probe, $EXP_DIR/analysis (summary.md, elements.json, PNGs),
         $EXP_DIR/project_{translation,rotation,all} (group-only PCA, 7-D -> 3-D projections)
USAGE
exit 0; fi
launch rid.probe --out "$EXP_DIR/probe" \
  --suite "$SUITE" --task-id "$TASK_ID" --episodes 15 --max-states 50 \
  --directions="$DIRECTIONS" --alphas "$ALPHAS" --editors "direct,inv:$METHOD" "$@"
if has_flag --dry-run "$@" || has_flag --check "$@"; then exit 0; fi
analyze experiments.noise_action_map.direction_templates.analyze_elements "$EXP_DIR/probe/probe.npz" --out "$EXP_DIR/analysis" --dims act
analyze experiments.noise_action_map.direction_templates.analyze_elements "$EXP_DIR/probe/probe.npz" --out "$EXP_DIR/analysis_all32" --dims all
for group in translation rotation all; do   # PCA on one group (xyz only, ...) and 7-D -> 3-D projections
  analyze experiments.noise_action_map.direction_templates.project_elements "$EXP_DIR/probe/probe.npz" --out "$EXP_DIR/project_$group" \
    --method "inv:$METHOD" --directions "$group"
done
