#!/usr/bin/env bash
# flow_inversion 1b: noise -> action -> noise with the three inversions.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/flow_inversion}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [EXP_DIR=runs/noise_action_map/flow_inversion] bash experiments/noise_action_map/flow_inversion/run_1b_noise_roundtrip.sh [options]

Can noise -> action -> noise work?  z ~ N(0,I), A = denoise(o, z), z' = invert(o, A),
report MSE(z, z') (all / action-aligned / padded dims), cos(z, z') and the action
error after decoding z' again. An unrelated N(0,I) sample would give MSE = 2.

The probe records this for every state, so when $EXP_DIR/1a_probe/probe.npz exists
(run_1a) it is only analyzed. Otherwise a fast probe without simulator branches
(--no-exec) is collected in $EXP_DIR/1b_probe; options are passed to it.
Outputs: $EXP_DIR/1b_analysis (summary.md, noise_roundtrip.json)
USAGE
exit 0; fi
probe="$EXP_DIR/1a_probe/probe.npz"
if [[ ! -f "$probe" ]]; then
  launch rid.probe --out "$EXP_DIR/1b_probe" \
    --suite "${SUITE:-libero_goal}" --task-id "${TASK_ID:-0}" --episodes 15 --max-states 50 \
    --editors inv:frs,inv:flowdagger,inv:unisteer --directions=+x --alphas 0.25 \
    --fp-per-step 5 --unisteer-iters 16 --save-videos 0 --no-exec "$@"
  if has_flag --dry-run "$@" || has_flag --check "$@"; then exit 0; fi
  probe="$EXP_DIR/1b_probe/probe.npz"
fi
analyze experiments.noise_action_map.flow_inversion.analyze 1b --probe "$probe" --out "$EXP_DIR/1b_analysis"
