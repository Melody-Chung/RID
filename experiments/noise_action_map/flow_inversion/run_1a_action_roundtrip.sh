#!/usr/bin/env bash
# flow_inversion 1a: action -> noise -> action with the FRS, FlowDAgger and UniSteer inversions.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/flow_inversion}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [EXP_DIR=runs/noise_action_map/flow_inversion] [SUITE=libero_goal] [TASK_ID=0] bash experiments/noise_action_map/flow_inversion/run_1a_action_roundtrip.sh [options]

Which inversion reconstructs an action chunk best?  For each probed state:
  A_base = denoise(o, z_base); A_ref = A_base + alpha * direction
  z = invert(o, A_ref) with FRS / FlowDAgger / UniSteer; A_rec = denoise(o, z)
  report MSE and difference rate ||A_rec - A_ref|| / ||A_ref||, execute A_rec
  and direct A_ref from the same sim snapshot, compare hand motion and GIFs.
The 'none' request (alpha 0) inverts A_base itself = inversion error floor.

Defaults: libero_goal task 0, 15 episodes, 50 states, six directions, alpha 0.25,0.5,
          FlowDAgger 5 refinements/step, UniSteer 16 iterations/step.
Any launcher/probe option overrides them (see scripts/launch.sh --help), e.g.
  --gpu 0 --suite libero_goal --task-id 3 --episodes 2 --max-states 4 --no-exec
Outputs: $EXP_DIR/1a_probe (probe.npz, GIFs, logs), $EXP_DIR/1a_analysis (summary.md, action_roundtrip.json)
USAGE
exit 0; fi
probe="$EXP_DIR/1a_probe"
launch rid.probe --out "$probe" \
  --suite "${SUITE:-libero_goal}" --task-id "${TASK_ID:-0}" --episodes 15 --max-states 50 \
  --editors direct,inv:frs,inv:flowdagger,inv:unisteer \
  --fp-per-step 5 --unisteer-iters 16 --save-videos 2 "$@"
if has_flag --dry-run "$@" || has_flag --check "$@"; then exit 0; fi
analyze experiments.noise_action_map.flow_inversion.analyze 1a --probe "$probe/probe.npz" --out "$EXP_DIR/1a_analysis"
