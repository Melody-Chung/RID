#!/usr/bin/env bash
# direction_templates, single state: inverted +-x/y/z/rx/ry/rz noises vs the Gaussian prior, and what Gaussian samples do.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
OUT="${OUT:-runs/noise_action_map/direction_templates/elements/single_state}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [OUT=runs/noise_action_map/direction_templates/elements/single_state] bash experiments/noise_action_map/direction_templates/run_single_state.sh
       [--gpu 0] [--times 0,30] [--alphas 0.02,0.05,0.1,0.25,0.5] [--samples 200] [--method inv:flowdagger]

pi0-LIBERO on libero_goal task 0 (open the middle drawer), episode seed 0, states t=0 and t=30
(= direction_templates probe states 000 and 003, same noise). Per state: 12 directions x alphas inverted to noise,
z_none, 200 Gaussian samples; every branch executed 10 steps from the same snapshot.
Outputs: $OUT/single_state.npz, GIFs, $OUT/analysis/{summary.md, 02_pca2d_t*.png, 03_pca3d_t*.png,
         04_behaviour_t*.png, 05_labels.png, single_state.json}
USAGE
exit 0; fi
PI0_RESULT_FILE=single_state.npz launch experiments.noise_action_map.direction_templates.single_state --out "$OUT" "$@"
if has_flag --dry-run "$@" || has_flag --check "$@"; then exit 0; fi
analyze experiments.noise_action_map.direction_templates.analyze_single_state "$OUT/single_state.npz" --out "$OUT/analysis"
