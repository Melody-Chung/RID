#!/usr/bin/env bash
# Noise diversity of pi0-DROID and pi0.5-DROID on 184 logged frames, against pi0-LIBERO (states of noise_action_map/jacobian).
# Needs .local/data/droid_100_rlds (docs/DATA.md).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/policy_modes/noise_diversity/finetuned; M=experiments.policy_modes.noise_diversity
[[ -f $R/frames.npz ]] || policy rid.droid_data --rlds .local/data/droid_100_rlds --out $R
for m in pi0_droid pi05_droid; do
  policy $M.collect --config $m --checkpoint "$DROID_CHECKPOINTS/$m" --frames $R/frames.npz --out $R --batch 16
done
analyze $M.analyze --root $R --libero runs/noise_action_map/jacobian/collect --probe "$MAPPER"
# out-of-distribution noise: the same three models, noise scaled or replaced
for m in pi0_droid pi05_droid pi0_libero; do policy $M.ood --model $m --probe "$MAPPER" --out $R; done
analyze $M.ood --analyze --out $R
