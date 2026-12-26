#!/usr/bin/env bash
# Direction commands from an oracle, 16 libero_90 tasks x 10 start states, pi0.5-LIBERO:
# pi0.5 alone, reference executed, FRS (two variants), shrunk residual, hybrid, noise mapper (two strengths).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/mapper_vs_frs/frs_vs_residual; M=experiments.mapper_vs_frs.frs_vs_residual; C=(--checkpoint "$PI05_CHECKPOINT" --workers 10 --resume)
CANDIDATES=9,12,13,14,18,19,30,36,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,65,66,67,68,71,72
launch $M.run_steering --out $R/stage0 "${C[@]}" --task-ids $CANDIDATES --episodes 10 --seed 100 --arms base --gif-seeds 1
analyze $M.tools select --run $R/stage0 --out $R/stage0/tasks.json                       # tasks pi0.5 fails alone
TASKS=$(python3 -c "import json; print(','.join(map(str, json.load(open('$R/stage0/tasks.json'))['chosen'])))")
launch $M.run_steering --out $R/calib "${C[@]}" --task-ids $TASKS --episodes 10 --seed 90 --arms calib --gif-seeds 0
analyze $M.tools lam --run $R/calib --out $R/calib/calib.json                            # lambda = how much of the command FRS keeps
launch $M.run_steering --out $R/stage1 "${C[@]}" --task-ids $TASKS --episodes 10 --seed 100 \
  --arms base,direct,frs,blend,hybrid,frs_paper,map,map_lam --calib-json $R/calib/calib.json --gif-seeds 1
analyze $M.analyze_steering --run $R/stage1 --stage0 $R/stage0 --calib $R/calib/calib.json --out $R/report1b
