#!/usr/bin/env bash
# How much of the action variance does ordinary noise decide? pi0- and pi0.5-LIBERO, trained and unseen tasks.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
R=runs/policy_modes/variance_share; M=experiments.policy_modes.variance_share
[[ -d $R/obs ]] || launch $M.collect_obs --checkpoint "$PI0_CHECKPOINT" --out $R/obs
for m in pi05 pi0; do for s in unseen trained; do policy $M.collect --model $m --set $s --out $R/full; done; done
policy $M.directed                         # deliberate pushes of 0-10 sigma along the most effective direction
analyze $M.analyze --run $R/full --out $R/report
