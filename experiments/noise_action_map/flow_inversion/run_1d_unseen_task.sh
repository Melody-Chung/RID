#!/usr/bin/env bash
# flow_inversion 1d (optional): repeat 1a/1b on an unseen task (libero_90 is not in pi0_libero's training data).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/flow_inversion}"
SUITE="${SUITE:-libero_90}"
TASK_ID="${TASK_ID:-0}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [SUITE=libero_90] [TASK_ID=0] [EXP_DIR=runs/noise_action_map/flow_inversion] bash experiments/noise_action_map/flow_inversion/run_1d_unseen_task.sh [options]

Same probe as 1a (direct + FRS + FlowDAgger + UniSteer, six translation directions) on an
unseen task, then the 1a and 1b reports. Pick TASK_ID with baseline first.
Outputs: $EXP_DIR/1d_probe, $EXP_DIR/1d_1a_analysis, $EXP_DIR/1d_1b_analysis
USAGE
exit 0; fi
launch rid.probe --out "$EXP_DIR/1d_probe" \
  --suite "$SUITE" --task-id "$TASK_ID" --max-t 400 --episodes 15 --max-states 50 \
  --editors direct,inv:frs,inv:flowdagger,inv:unisteer "$@"
if has_flag --dry-run "$@" || has_flag --check "$@"; then exit 0; fi
analyze experiments.noise_action_map.flow_inversion.analyze 1a --probe "$EXP_DIR/1d_probe/probe.npz" --out "$EXP_DIR/1d_1a_analysis"
analyze experiments.noise_action_map.flow_inversion.analyze 1b --probe "$EXP_DIR/1d_probe/probe.npz" --out "$EXP_DIR/1d_1b_analysis"
