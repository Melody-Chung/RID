#!/usr/bin/env bash
# "Go now or hold?" on pi0.5-DROID.
#   bash run.sh offline   the VLM's call on logged states, through each interface   (needs a VLM login and mode_commitment's data)
#   bash run.sh gate      can pi0.5-DROID lift an object in the DROID-like LIBERO scene at all?
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/gripper_commands/go_or_hold; M=experiments.gripper_commands.go_or_hold
case "${1:-}" in
  offline) for step in build ask analyze; do analyze $M.offline $step --out $R/a1; done ;;
  gate)    PI0_RESULT_FILE=summary.md launch $M.closed_loop_gate --checkpoint "$DROID_CHECKPOINTS/pi05_droid" --out $R/b0 --resume --episodes 10 ;;
  *) sed -n '2,4p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
