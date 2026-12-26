#!/usr/bin/env bash
# flow_inversion 1c: do direction templates from each inversion generalize to unseen states?
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
EXP_DIR="${EXP_DIR:-runs/noise_action_map/flow_inversion}"
METHODS="${METHODS:-frs flowdagger unisteer}"
if has_flag --help "$@" || has_flag -h "$@"; then cat <<'USAGE'
Usage: [EXP_DIR=runs/noise_action_map/flow_inversion] [METHODS="frs flowdagger unisteer"] \
       bash experiments/noise_action_map/flow_inversion/run_1c_unseen_state.sh [options]

Generalize to unseen states?  For each method, templates are built from the 1a probe:
  template[dir, alpha] = mean over training states of (z_dir - z_none)
and applied to held-out init states without any inversion:
  z_test = z_base_test + template;  A_test = denoise(o_test, z_test)
Five arms per state: baseline, direct, transfer, shuffled (wrong labels), random
(same L2 norm). Test init states skip the training ones automatically.

Needs $EXP_DIR/1a_probe/probe.npz (run_1a first). Options go to the transfer module
(e.g. --gpu 0 --episodes 15 --max-states 50, or --suite/--task-id for another task).
Outputs: $EXP_DIR/1c_<method>/ (report.json, summary.md, charts, GIFs),
         $EXP_DIR/1c_analysis/summary.md comparing the methods
USAGE
exit 0; fi
source_probe="$EXP_DIR/1a_probe/probe.npz"
has_flag --dry-run "$@" || [[ -f "$source_probe" ]] || die "Missing $source_probe; run run_1a_action_roundtrip.sh first"
runs=()
for method in $METHODS; do
  launch rid.transfer --out "$EXP_DIR/1c_$method" \
    --source "$source_probe" --method "inv:$method" "$@"
  runs+=("$EXP_DIR/1c_$method")
done
if has_flag --dry-run "$@" || has_flag --check "$@"; then exit 0; fi
analyze experiments.noise_action_map.flow_inversion.analyze 1c --runs "${runs[@]}" --out "$EXP_DIR/1c_analysis"
