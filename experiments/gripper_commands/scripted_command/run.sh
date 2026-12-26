#!/usr/bin/env bash
# A scripted gripper-only command ("grasp now", "release now", "do not grasp"), through the noise or as a gripper residual.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/gripper_commands/scripted_command; M=experiments.gripper_commands.scripted_command
launch $M.run_grip --out $R/full --probe "$MAPPER" --suite libero_90 --task-ids 46,58 --episodes 10 --seed 100 --max-t 400
analyze $M.analyze --run $R/full --out $R/report
