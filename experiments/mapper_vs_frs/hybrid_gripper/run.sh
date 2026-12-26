#!/usr/bin/env bash
# Position through the action residual, gripper through the noise: 9 arms x 150 episodes (libero_90 tasks 46-49).
# Loads the RL checkpoints of retarget_rl (run_positions.sh).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/mapper_vs_frs/hybrid_gripper; M=experiments.mapper_vs_frs.hybrid_gripper
launch $M.run_hybrid --out $R/full --workers 8
analyze $M.analyze --run $R/full --out $R/report
