#!/usr/bin/env bash
# Ceiling of any noise selector: an oracle tries each candidate noise in the simulator (8 candidates, 24-step look-ahead).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/planner_steering/oracle_selection; M=experiments.planner_steering.oracle_selection
launch $M.run_oracle --out $R/full --task-ids 46,58 --episodes 10 --seed 100 --max-t 400 \
  --arms pass8,oracle_noise,oracle_resid,greedy_noise --greedy-tasks 46 --K 8 --L 24
analyze $M.analyze --run $R/full --out $R/report
