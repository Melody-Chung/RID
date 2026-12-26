#!/usr/bin/env bash
# Train a noise policy (DSBC) and a residual policy on the same successful FRS episodes, then run them without a commander.
# Run run_steering.sh first.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/mapper_vs_frs/frs_vs_residual; M=experiments.mapper_vs_frs.frs_vs_residual; C=(--checkpoint "$PI05_CHECKPOINT" --workers 10 --resume)
TASKS=$(python3 -c "import json; print(','.join(map(str, json.load(open('$R/stage0/tasks.json'))['chosen'])))")
launch $M.run_distill --out $R/s2data "${C[@]}" --task-ids $TASKS --episodes 20 --seed 100 --arms frs_rec --gif-seeds 0
analyze $M.train_distill --data $R/s2data --out $R/learners
TRAINED=$(python3 -c "import json; r = json.load(open('$R/learners/train_report.json')); print(','.join(k for k, v in r.items() if v.get('trained')))")
launch $M.run_distill --out $R/s2eval "${C[@]}" --task-ids $TRAINED --episodes 10 --seed 120 --arms base,dsbc,rbc,rbc_tr \
  --learners $R/learners --perturbs 0,6 --gif-seeds 1                                      # normal start and 6 cm off
analyze $M.analyze_distill --eval $R/s2eval --data $R/s2data --learners $R/learners --stage1 $R/stage1 --out $R/report2
