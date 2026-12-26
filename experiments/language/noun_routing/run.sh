#!/usr/bin/env bash
# Where between the prompt and the action does the object noun stop mattering? Activation patching on saved states.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/language/noun_routing; M=experiments.language.noun_routing
[[ -f $R/states/states.npz ]] || launch $M.collect_states --out $R/states --resume
policy $M.diagnose --checkpoint "$PI0_CHECKPOINT"  --out $R/pi0  --batch 16
policy $M.diagnose --checkpoint "$PI05_CHECKPOINT" --out $R/pi05 --batch 16
analyze $M.analyze --run pi0=$R/pi0 --run pi05=$R/pi05 --out $R/report
