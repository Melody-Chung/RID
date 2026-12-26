#!/usr/bin/env bash
# Pre-registered check of the three bowl tasks on 20 new start states each (DESIGN_bowl_confirm.md).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/mapper_vs_frs/frs_vs_residual; M=experiments.mapper_vs_frs.frs_vs_residual
for s in 110 120; do
  launch $M.run_steering --checkpoint "$PI05_CHECKPOINT" --out $R/bowl_confirm/s$s --task-ids 13,14,36 --episodes 10 --seed $s \
    --arms blend,map_lam,base --calib-json $R/calib/calib.json --workers 10 --gif-seeds 1
done
analyze $M.analyze_bowl_confirm --run $R/bowl_confirm --old $R/stage1 --out $R/bowl_confirm/summary.json
