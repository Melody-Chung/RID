#!/usr/bin/env bash
# Does the recovered noise of the same pi0.5 mark the route? Small policies of multimodal_policies/avoiding as reference.
# Run run_routes.sh first (start observation).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/multimodal_policies/avoiding_pi05/inversion; M=experiments.multimodal_policies.avoiding_pi05
mkdir -p $R/full
policy $M.demo_states --out $R/states.npz
policy $M.invert_pi05 --checkpoint "$PI05_AVOIDING_CHECKPOINT" --states $R/states.npz --out $R/full/pi05.npz --batch 8
for s in 0 1 2; do for k in "" _k2; do small $M.invert_small --states $R/states.npz --name flow_s$s$k --out $R/full/flow_s$s$k.npz; done; done
analyze $M.analyze_inversion --run $R/full --out $R/report
analyze $M.check_modes $R/full $R/check_modes.json
analyze $M.figure_inversion $R/full $R/report
