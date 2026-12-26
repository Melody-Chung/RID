#!/usr/bin/env bash
# D3IL Avoiding: is a jump between two routes worse as an action residual than as a noise change?
# First convert the demonstrations (docs/DATA.md): small experiments.multimodal_policies.avoiding.convert_demos --src ...
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/multimodal_policies/avoiding; M=experiments.multimodal_policies.avoiding
[[ -f $R/data/train.npz ]] || small $M.data
for s in 0 1 2; do small $M.train --steps 40000 --seed $s & done; wait
for p in $R/models/*.pt; do small $M.part_a --model $p; done                              # are the routes there?
small $M.choose $R                                                                        # earliest training step that passes the gates
K=$("$SMALL_POLICY_PYTHON" -c "import json; print(json.load(open('$R/chosen.json'))['chosen']['suffix'])")
for x in "$K" ""; do for s in 0 1 2; do small $M.part_b --model $R/models/flow_s$s$x.pt; done; done
small_cpu $M.analyze
for s in 0 1 2; do small $M.shared_direction --name flow_s$s$K; done                       # one noise direction for all states?
small $M.video --name flow_s0$K
