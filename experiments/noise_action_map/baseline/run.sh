#!/usr/bin/env bash
# Baseline success rate of unmodified pi0-LIBERO; reuses the probe launcher.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
for arg in "$@"; do
  if [[ "$arg" == --help || "$arg" == -h ]]; then
    cat <<'EOF'
Usage: bash experiments/noise_action_map/baseline/run.sh [options]
Roll out the frozen pi0-LIBERO policy (no noise edits) and record task success.

Options: --suite libero_goal|libero_spatial|libero_object|libero_10|libero_90
         --task-ids 0,3,5 | all    --episodes 10   --seed 0
         --max-t N (default: OpenPI budget per suite)   --exec-steps 5
         --save-videos 2   --gpu 0   --out runs/noise_action_map/baseline/TIMESTAMP
         --check   --dry-run   (plus path flags, see scripts/launch.sh --help)

Examples:
  # Seen: which libero_goal tasks does pi0 solve?
  bash experiments/noise_action_map/baseline/run.sh --suite libero_goal --task-ids all --episodes 10
  # Unseen: libero_90 is not in pi0_libero's training data
  bash experiments/noise_action_map/baseline/run.sh --suite libero_90 --task-ids 0,1,2,3,4 --episodes 10

Output: eval.json, summary.md, taskNN/*.gif, taskNN/simulator.log.
EOF
    exit 0
  fi
done
export PI0_EXPERIMENT_MODULE=experiments.noise_action_map.baseline.eval_policy
export PI0_RESULT_FILE=summary.md
exec bash "$ROOT/scripts/launch.sh" \
  --out "$ROOT/runs/noise_action_map/baseline/$(date +%Y%m%d-%H%M%S)" "$@"
