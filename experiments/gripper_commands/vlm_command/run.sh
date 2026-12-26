#!/usr/bin/env bash
# A live VLM gives only the gripper command, through the noise or as a residual (needs a VLM login, docs/INSTALL.md).
#   bash run.sh every_chunk         strong VLM, asked every chunk                     (8 seeds, 448 episodes)
#   bash run.sh once                strong VLM, asked once per grasp                  (12 seeds)
#   bash run.sh once_weak           weak VLM, asked once; same start states as once   (12 seeds)
#   bash run.sh once_weak_confirm   pre-registered check on 24 new seeds
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/gripper_commands/vlm_command; M=experiments.gripper_commands.vlm_command
T=(--probe "$MAPPER" --suite libero_90 --task-ids 46,58); WEAK=(--vlm-model gpt-5.6-luna --vlm-effort low)
case "${1:-}" in
  every_chunk)
    for s in 100 101 102 103 104 105 106 107; do launch $M.run_grip --out $R/grip/b$s "${T[@]}" --episodes 1 --seed $s; done
    analyze $M.analyze --grip "$R/grip/b*" --out $R/report ;;
  once)
    mkdir -p $R/once/all
    for s in 110 112 114 116 118 120; do
      launch $M.run_grip_once --out $R/once/full/b$s "${T[@]}" --episodes 2 --seed $s
      for t in 46 58; do ln -sfn "$PWD/$R/once/full/b$s/libero_90_$t" "$R/once/all/b${s}_$t"; done
    done
    analyze $M.analyze_once --run $R/once/all --out $R/once/report ;;
  once_weak)
    for s in 110 112 114 116 118 120; do
      launch $M.run_grip_once --out $R/once_weak/full/b$s "${T[@]}" --episodes 2 --seed $s \
        --arms once_pos_noise,once_pos_resid,once_img_noise,once_img_resid "${WEAK[@]}"
    done
    analyze $M.analyze_weak --weak $R/once_weak/full --astra $R/once/full --out $R/once_weak/report ;;
  once_weak_confirm)
    for s in 122 126 130 134 138 142; do
      launch $M.run_grip_once --out $R/once_weak_confirm/full/b$s "${T[@]}" --episodes 4 --seed $s --heights 10,15 \
        --arms pi0,once_pos_noise,once_pos_resid,once_pos_resid_must,resid_24 "${WEAK[@]}"
    done
    analyze $M.analyze_confirm --run $R/once_weak_confirm/full --out $R/once_weak_confirm/report ;;
  *) sed -n '2,6p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
