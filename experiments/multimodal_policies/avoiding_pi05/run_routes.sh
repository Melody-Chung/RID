#!/usr/bin/env bash
# Does a pi0.5 fine-tuned on D3IL Avoiding keep several routes, and does the noise choose among them?
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/multimodal_policies/avoiding_pi05/routes; M=experiments.multimodal_policies.avoiding_pi05; C=(--checkpoint "$PI05_AVOIDING_CHECKPOINT")
policy $M.rollout "${C[@]}" --out $R/fixed50 --episodes 50 --videos 6 --save-obs 2
policy $M.openloop "${C[@]}" --obs $R/fixed50/obs.npz --out $R/openloop --noises 128 --episodes 0,1
analyze $M.analyze_routes --run $R/fixed50 --openloop $R/openloop --out $R/report
