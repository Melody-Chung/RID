#!/usr/bin/env bash
# row_profile: is the per-row noise gain set by pi0's uncertainty, and does it explain the templates?
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/row_profile}"
PROBE="${PROBE:-runs/noise_action_map/direction_templates/elements/probe/probe.npz}"
METHOD="${METHOD:-flowdagger}"
SUITE="${SUITE:-libero_goal}"
TASK_ID="${TASK_ID:-0}"
EXTRA_TASKS="${EXTRA_TASKS-libero_goal:8 libero_spatial:0 libero_90:46}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [EXP_DIR=runs/noise_action_map/row_profile] [PROBE=runs/.../elements/probe/probe.npz] [METHOD=flowdagger]
       [SUITE=libero_goal TASK_ID=0] [EXTRA_TASKS="libero_goal:8 libero_spatial:0 libero_90:46" | ""]
       bash experiments/noise_action_map/row_profile/run.sh [--gpu 0]

No inversion, no branch execution: per state, S=64 noise samples give the spread sigma[h,d];
+-pushes of each noise dim (all rows, three sizes; single rows) give the gain g[h,d].
  matched  same seeds / states as the direction_templates probe (advance 10, 13 episodes, 50 states), so the
           inverted dz there can be compared with offset * a_int / g at the SAME state   -> $EXP_DIR/matched
  phases   states 40 steps apart (before and after grasp)                                -> $EXP_DIR/phases
  extra    the phases protocol on EXTRA_TASKS (H1 only; no templates there)              -> $EXP_DIR/<suite>_<task>
Each run: gain.npz, then analysis/summary.md, row_profile.json, 01_profiles.png. Roughly 10-20 min per run.
USAGE
exit 0; fi
run() {  # run NAME SUITE TASK [collector args...]
  local name="$1" suite="$2" task="$3"; shift 3
  if [[ -f "$EXP_DIR/$name/gain.npz" ]]; then echo "[row_profile] $name: gain.npz exists, analysis only"
  else
    launch experiments.noise_action_map.row_profile.collect --out "$EXP_DIR/$name" \
      --suite "$suite" --task-id "$task" "$@"
  fi
  if has_flag --dry-run "$@" || has_flag --check "$@"; then return 0; fi
  local probe_args=()
  [[ "$name" == matched && -f "$PROBE" ]] && probe_args=(--probe "$PROBE" --method "inv:$METHOD")
  analyze experiments.noise_action_map.row_profile.analyze "$EXP_DIR/$name/gain.npz" \
    --out "$EXP_DIR/$name/analysis" "${probe_args[@]}"
}
has_flag --dry-run "$@" || [[ -f "$PROBE" ]] || echo "[row_profile] warning: $PROBE missing; H2 (template check) is skipped" >&2
run matched "$SUITE" "$TASK_ID" --seed 0 --episodes 13 --states-per-episode 4 --max-states 50 --advance-steps 10 "$@"
run phases "$SUITE" "$TASK_ID" --seed 0 --episodes 8 --states-per-episode 4 --max-states 32 --advance-steps 40 "$@"
for spec in $EXTRA_TASKS; do
  run "${spec%%:*}_${spec##*:}" "${spec%%:*}" "${spec##*:}" --seed 0 --episodes 8 --states-per-episode 4 \
    --max-states 32 --advance-steps 40 "$@"
done
