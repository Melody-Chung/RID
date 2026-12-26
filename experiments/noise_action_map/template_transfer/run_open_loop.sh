#!/usr/bin/env bash
# template_transfer: sample fresh noise + a direction noise found earlier -> pi0 -> does the action align?
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/template_transfer/open_loop}"
SOURCE="${SOURCE:-runs/noise_action_map/direction_templates/elements/probe/probe.npz}"
METHOD="${METHOD:-flowdagger}"
UNSEEN_SUITE="${UNSEEN_SUITE-libero_90}"
UNSEEN_TASK_ID="${UNSEEN_TASK_ID:-0}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [SOURCE=runs/noise_action_map/direction_templates/elements/probe/probe.npz] [METHOD=flowdagger] [EXP_DIR=runs/noise_action_map/template_transfer/open_loop]
       [UNSEEN_SUITE=libero_90|""] [UNSEEN_TASK_ID=0] bash experiments/noise_action_map/template_transfer/run_open_loop.sh [options]

Direction noise: template[c, alpha] = mean over SOURCE states of (z_c - z_none) for inv:METHOD
(default source: the direction_templates probe, i.e. all 7-DOF element directions).
At new states, with no inversion:  z = z_base (fresh N(0,I)) + template  ->  pi0 denoise -> A.
Arms: baseline, direct (the prompt action itself), transfer, shuffled (another direction's
template), random (same norm). Reported: robot hit rate per direction and action alignment
(cosine between the decoded action change and the asked 7-D direction).
  (a) same task, held-out init states        -> $EXP_DIR/same_task
  (b) unseen task UNSEEN_SUITE/UNSEEN_TASK_ID -> $EXP_DIR/unseen_task  (skip with UNSEEN_SUITE="")
Options go to the transfer module (e.g. --gpu 0 --episodes 15 --max-states 50).
USAGE
exit 0; fi
has_flag --dry-run "$@" || [[ -f "$SOURCE" ]] || die "Missing $SOURCE; run direction_templates first (or set SOURCE)"
launch rid.transfer --out "$EXP_DIR/same_task" --source "$SOURCE" --method "inv:$METHOD" "$@"
if [[ -n "$UNSEEN_SUITE" ]]; then
  launch rid.transfer --out "$EXP_DIR/unseen_task" --source "$SOURCE" --method "inv:$METHOD" \
    --suite "$UNSEEN_SUITE" --task-id "$UNSEEN_TASK_ID" --max-t 400 "$@"
fi
