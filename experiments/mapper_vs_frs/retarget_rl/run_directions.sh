#!/usr/bin/env bash
# The same task with direction commands only: the paper's FRS against the noise mapper, each alone and with DSRL,
# then the trained policies evaluated on the whole task (object into the basket).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/mapper_vs_frs/retarget_rl; M=experiments.mapper_vs_frs.retarget_rl
launch $M.direction_commands --out $R/frs_paper --workers 8 --eval-seeds 140-149                 # no RL: FRS, mapper, residual
for c in frs:pfrs mapper:pmap none:pplain; do                                                     # with DSRL; none = plain DSRL
  launch $M.direction_commands_dsrl --out $R/panel_b/${c#*:} --workers 8 --train-episodes 800 --eval-every 200 \
    --eval-seeds 140-149 --center ${c%:*} --name ${c#*:}_dsrl_s0
done
analyze $M.analyze_direction_commands --run $R/panel_b --out $R/panel_b_report
launch $M.gripper_check --out $R/gripper_check --workers 8 --eval-seeds 140-149          # why does FRS + DSRL close the gripper early?
for a in frs mapper frsdsrl mapperdsrl plaindsrl residual residual053 pi0 \
         frsdsrloff mapperdsrloff plaindsrloff frsnocarry mappernocarry residualnocarry \
         frsdsrlnocarry mapperdsrlnocarry residual053nocarry; do
  launch $M.place_eval --out $R/place/$a --arm $a --eval-seeds 140-149 --workers 8 --max-t 420 --name place_$a
done
analyze $M.analyze_place --run $R/place --out $R/place/report
