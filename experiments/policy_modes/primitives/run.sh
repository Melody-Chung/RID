#!/usr/bin/env bash
# Are primitives (approach, descend, grasp, lift ...) written in the noise? 3 unseen tasks x 6 episodes.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/policy_modes/primitives/collect; M=experiments.policy_modes.primitives
launch $M.collect --out $R --probe "$MAPPER" --suite libero_90 --task-ids 58,46,33 \
  --episodes 6 --seed 100 --max-t 300 --batch 16 --drivers oracle,pi0
analyze $M.analyze $R --probe "$MAPPER"
