#!/usr/bin/env bash
# Push-T: small flow policies trained on data where both routes around the block are right, against one-side data.
# Needs the public Push-T replay file (docs/DATA.md).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/multimodal_policies/pusht; M=experiments.multimodal_policies.pusht
[[ -f $R/data/both.npz ]] || small $M.data
T=($M.train --steps 40000)
for s in 0 1 2; do for d in both one-side; do small "${T[@]}" --data $d --seed $s; done; done
small "${T[@]}" --data human --seed 0
small "${T[@]}" --data both --kind regress --seed 0                                       # regression baseline
for p in $R/models/*.pt $R/models/snap/*.pt; do small $M.part_a --model $p; done         # what does the noise decide?
small $M.memorize $R/models/*.pt $R/models/snap/*.pt | grep '^{' > $R/memorize.jsonl
for s in 0 1 2; do for d in both one-side; do                                              # steering, step 2,000 and step 40,000
  small $M.part_b --model $R/models/snap/flow_${d}_s${s}_k2.pt
  small $M.part_b --model $R/models/flow_${d}_s$s.pt
done; done
small_cpu $M.analyze
for d in both one-side; do small $M.video --name flow_${d}_s0_k2; done
