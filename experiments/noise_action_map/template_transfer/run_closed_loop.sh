#!/usr/bin/env bash
# template_transfer (closed loop): closed-loop steered rollouts on unseen tasks, with side-by-side GIFs.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/template_transfer/closed_loop}"
SOURCE="${SOURCE:-runs/noise_action_map/direction_templates/elements/probe/probe.npz}"
METHOD="${METHOD:-flowdagger}"
TASKS="${TASKS:-libero_90:46 libero_90:0}"
DIRECTIONS="${DIRECTIONS:-+y,-y}"
ALPHA="${ALPHA:-0.25}"
EPISODES="${EPISODES:-3}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [EXP_DIR=runs/noise_action_map/template_transfer/closed_loop] [SOURCE=.../elements/probe/probe.npz] [METHOD=flowdagger]
       [TASKS="libero_90:46 libero_90:0"] [DIRECTIONS=+y,-y] [ALPHA=0.25] [EPISODES=3]
       bash experiments/noise_action_map/template_transfer/run_closed_loop.sh [--gpu 0] [rollout options]

Whole episodes where the same delta noise is added at every re-plan (no inversion):
baseline | direct (action offset) | transfer (template) | naive, from the same initial state.
Templates come from SOURCE (seen task libero_goal 0); TASKS are unseen (libero_90).
Which world axis is "right" in the camera depends on the view: run both signs (+y,-y) and
read the GIFs. Extra options go to rollout.py, e.g. --steer-from 50 --steer-until 150 to
see release and recovery, or --max-t 400.
Outputs per task: $EXP_DIR/<suite>_<task>/ep<seed>_<dir>_*.gif, 01_trajectories.png, summary.md
USAGE
exit 0; fi
has_flag --dry-run "$@" || [[ -f "$SOURCE" ]] || die "Missing $SOURCE (direction_templates probe)"
for spec in $TASKS; do
  launch experiments.noise_action_map.template_transfer.rollout --out "$EXP_DIR/${spec%%:*}_${spec##*:}" \
    --source "$SOURCE" --method "inv:$METHOD" --suite "${spec%%:*}" --task-id "${spec##*:}" \
    --episodes "$EPISODES" --directions "$DIRECTIONS" --alpha "$ALPHA" "$@"
done
