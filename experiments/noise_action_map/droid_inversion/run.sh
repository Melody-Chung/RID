#!/usr/bin/env bash
# Flow inversion on pi0.5-DROID and pi0-DROID, on logged DROID frames (no simulator).
# Needs frames.npz of policy_modes/noise_diversity (rid.droid_data).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/noise_action_map/droid_inversion
for m in pi05_droid pi0_droid; do
  policy experiments.noise_action_map.droid_inversion.collect --config $m --checkpoint "$DROID_CHECKPOINTS/$m" --out $R/$m
done
analyze experiments.noise_action_map.droid_inversion.analyze --run pi05_droid=$R/pi05_droid --run pi0_droid=$R/pi0_droid --out $R/report
