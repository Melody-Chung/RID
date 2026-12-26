#!/usr/bin/env bash
# One planner call per sub-goal, then pi0's noise is drawn from the half-space that points toward the target.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/planner_steering/truncated_noise; M=experiments.planner_steering.truncated_noise
policy $M.calib --checkpoint "$PI0_CHECKPOINT" --out $R/calib
launch $M.closed --out $R/closed --probe "$MAPPER" --calib $R/calib/calib.json \
  --suite libero_90 --task-ids 46,58 --episodes 10 --seed 100 --max-t 400 --errors 0,3
analyze $M.analyze --closed $R/closed --calib $R/calib --out $R/report
