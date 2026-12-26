#!/usr/bin/env bash
# Noise -> action Jacobian along closed-loop episodes (3 unseen tasks, driven by the oracle planner and by pi0 alone).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/noise_action_map/jacobian
launch experiments.noise_action_map.jacobian.collect --out $R/collect --probe "$MAPPER" \
  --suite libero_90 --task-ids 58,46,33 --episodes 3 --seed 100 --max-t 300 --batch 16 --drivers oracle,pi0
analyze experiments.noise_action_map.jacobian.analyze --root $R/collect --probe "$MAPPER"
# does the disagreement between pi0's samples tell when to call the planner?
analyze experiments.noise_action_map.jacobian.trigger --root $R/collect --probe "$MAPPER" --out $R/trigger_jacobian
analyze experiments.noise_action_map.jacobian.trigger --root runs/policy_modes/primitives/collect --probe "$MAPPER" --out $R/trigger_primitives
