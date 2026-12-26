#!/usr/bin/env bash
# "from the top" / "from the side": does a grasp instruction change the grasp of pi0 / pi0.5?
# Phase 0: pi0.5 inversion check and scripted grasps. Phase 1: the instructions, closed loop.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/language/grasp_words; M=experiments.language.grasp_words
T=runs/noise_action_map/direction_templates; G=runs/noise_action_map/flow_inversion/pi05_vs_pi0
EXP_DIR=$T/elements_pi05 bash experiments/noise_action_map/direction_templates/run_elements.sh --checkpoint "$PI05_CHECKPOINT"
for part in 1a 1b; do
  analyze experiments.noise_action_map.flow_inversion.analyze $part --probe $T/elements_pi05/probe/probe.npz --out $G/pi05_$part
  analyze experiments.noise_action_map.flow_inversion.analyze $part --probe $T/elements/probe/probe.npz --out $G/pi0_$part
done
launch $M.feasibility --out $R/phase0/feasibility --suite libero_90 --task-ids 46,58 --seeds 100-109 --modes top,lateral,side,side75
for h in 3.0 2.5; do                                         # lateral grasps lower on the object
  launch $M.feasibility --out $R/phase0/lat_below$h --task-ids 58,46 --seeds 100-104 --modes lateral,top --gifs 1 --below-top $h
done
PI0_RESULT_FILE=summary.md launch $M.prompt_test --checkpoint "$PI05_CHECKPOINT" --out $R/phase1/pi05
PI0_RESULT_FILE=summary.md launch $M.prompt_test --checkpoint "$PI0_CHECKPOINT"  --out $R/phase1/pi0
analyze $M.analyze_prompt $R/phase1/pi05 $R/phase1/pi0 --out $R/phase1/report
