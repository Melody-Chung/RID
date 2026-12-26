#!/usr/bin/env bash
# LIBERO-10 task 8 (two moka pots): which pot do the 50 demonstrations pick first, and which one do pi0 / pi0.5 pick?
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/policy_modes/subtask_order; M=experiments.policy_modes.subtask_order
analyze $M.moka_order --hdf5 .local/data/libero_10/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_demo.hdf5 --out $R/moka_order
launch $M.moka_rollout --checkpoint "$PI0_CHECKPOINT" --out $R/moka_rollout/state0_pi0 --episodes 1 --seed 0 --noise-seeds 50 --save-videos 10
launch $M.moka_rollout --checkpoint "$PI0_CHECKPOINT" --out $R/moka_rollout/pi0 --episodes 50 --save-videos 0
