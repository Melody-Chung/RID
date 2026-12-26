#!/usr/bin/env bash
# At pi0's decision points (states of noise_action_map/jacobian): a small noise push against a residual of the same intent.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/gripper_commands/decision_points; M=experiments.gripper_commands.decision_points
policy $M.collect --checkpoint "$PI0_CHECKPOINT" --out $R/full
analyze $M.analyze --run $R/full --out $R/report
policy $M.timing --checkpoint "$PI0_CHECKPOINT" --out $R/timing         # does the push move the gripper switch in time?
analyze $M.timing_analyze --raw $R/timing/raw.npz --out $R/timing_report
