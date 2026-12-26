#!/usr/bin/env bash
# "Grasp another object than the one you were told": the target position is known, DSRL around a moved noise centre.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/mapper_vs_frs/retarget_rl; M=experiments.mapper_vs_frs.retarget_rl
E=(--workers 8 --train-episodes 800 --eval-every 200 --eval-seeds 140-149)
launch $M.dsrl --out $R/dsrl        "${E[@]}" --arms shift_dsrl,dsrl,residual_rl
launch $M.dsrl --out $R/dsrl_res013 "${E[@]}" --arms residual_rl --eval-arms "" --b-res 0.13    # residual with the noise arms' reach
launch $M.dsrl --out $R/dsrl_frs    "${E[@]}" --arms frs_dsrl --eval-arms frs_center
analyze $M.analyze_dsrl --run $R/dsrl,$R/dsrl_res013,$R/dsrl_frs --out $R/dsrl_all_report
launch $M.transfer --out $R/transfer --workers 8 --tasks 46,47,48,49,50,51,52,53,54,55,56,57,58,59 --eval-seeds 140-149   # zero-shot
analyze $M.analyze_transfer --run $R/transfer --out $R/transfer_report
