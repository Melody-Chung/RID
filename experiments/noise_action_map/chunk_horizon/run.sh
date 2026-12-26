#!/usr/bin/env bash
# chunk_horizon: one H-step noise chunk doing different things; which k to execute and to analyze.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/chunk_horizon}"
METHOD="${METHOD:-flowdagger}"
SUITE="${SUITE:-libero_goal}"
TASK_ID="${TASK_ID:-0}"
SEGMENT_STEPS="${SEGMENT_STEPS:-5}"
EXEC_STEPS="${EXEC_STEPS:-50}"
DIRECTIONS="${DIRECTIONS:-+x,-x,+y,-y,+z,-z,+x>+z,+z>+x,+x>-x,+y>-y}"
EVAL_KS="${EVAL_KS-1 5 10 25 50}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [EXP_DIR=runs/noise_action_map/chunk_horizon] [METHOD=flowdagger] [SEGMENT_STEPS=5] [EXEC_STEPS=50]
       [DIRECTIONS=...] [EVAL_KS="1 5 10 25 50" | ""] bash experiments/noise_action_map/chunk_horizon/run.sh [options]

Probe: single directions and segmented prompts ("+x>+z" = +x on chunk rows 0..S-1, +z after),
each branch executed EXEC_STEPS steps open loop with per-step trajectories, rollout advancing
10 steps between probed states.
  5a  does one chunk do different things? (per-segment action / robot / noise alignment)
  5b  which k to execute? (hit, displacement, drift vs k; prompt fidelity per chunk row;
      plus baseline success of unmodified pi0 at --exec-steps k for k in EVAL_KS)
  5c  which k to analyze in noise space? (dz[:k] separability vs k)
Outputs: $EXP_DIR/probe, $EXP_DIR/eval_k<k>, $EXP_DIR/analysis
USAGE
exit 0; fi
launch rid.probe --out "$EXP_DIR/probe" \
  --suite "$SUITE" --task-id "$TASK_ID" --episodes 15 --max-states 50 \
  --directions="$DIRECTIONS" --alphas 0.25 --editors "direct,inv:$METHOD" \
  --segment-steps "$SEGMENT_STEPS" --exec-steps "$EXEC_STEPS" --advance-steps 10 "$@"
if has_flag --dry-run "$@" || has_flag --check "$@"; then exit 0; fi
mapfile -t gpu < <(gpu_args "$@")
evals=()
for k in $EVAL_KS; do
  PI0_EXPERIMENT_MODULE=experiments.noise_action_map.baseline.eval_policy PI0_RESULT_FILE=summary.md \
    bash "$ROOT/scripts/launch.sh" --out "$EXP_DIR/eval_k$k" "${gpu[@]}" \
    --suite "$SUITE" --task-ids "$TASK_ID" --episodes 10 --exec-steps "$k" --save-videos 1
  evals+=("$EXP_DIR/eval_k$k")
done
analyze experiments.noise_action_map.chunk_horizon.analyze "$EXP_DIR/probe/probe.npz" \
  --out "$EXP_DIR/analysis" --ks 1,2,5,10,20,50 ${evals[@]+--eval "${evals[@]}"}
