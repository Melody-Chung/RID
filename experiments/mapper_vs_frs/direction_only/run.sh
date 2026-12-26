#!/usr/bin/env bash
# One direction per episode, no distance, no positions, no controller: noise centre, residual, and RL on top of each.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/mapper_vs_frs/direction_only; M=experiments.mapper_vs_frs.direction_only
launch $M.run_directions --out $R/full --workers 8
analyze $M.analyze --run $R/full --out $R/report
