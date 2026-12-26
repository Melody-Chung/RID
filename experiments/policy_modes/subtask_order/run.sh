#!/usr/bin/env bash
# LIBERO-10 tasks whose goal does not fix an order: does the noise ever change which object is picked first?
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/policy_modes/subtask_order/order; M=experiments.policy_modes.subtask_order
launch $M.collect --checkpoint "$PI0_CHECKPOINT"  --out $R/pi0  --task-ids 0,1,7,8,4,6 --episodes 20
launch $M.collect --checkpoint "$PI05_CHECKPOINT" --out $R/pi05 --task-ids 0,1,7,8,4,6 --episodes 20
analyze $M.analyze --runs $R/pi0,$R/pi05 --out $R/report
