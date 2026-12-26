#!/usr/bin/env bash
# Do the noise templates still work under darker light, a moved camera and four more objects?
# Needs the direction_templates probe (templates are fitted on it).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/noise_action_map/scene_change; M=experiments.noise_action_map.scene_change
PI0_RESULT_FILE=scene.npz launch $M.collect --out $R/full
analyze $M.analyze --run $R/full --out $R/report
