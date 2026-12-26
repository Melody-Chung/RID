#!/usr/bin/env bash
# When does a flow VLA commit to a mode, and can that step be used to steer? Offline, three models, dev / test split.
# Needs frames.npz of noise_diversity and the states of noise_action_map/jacobian.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/policy_modes/mode_commitment; M=experiments.policy_modes.mode_commitment
for split in dev test; do                                    # test is run once, with everything frozen on dev
  for m in pi05_droid pi0_droid pi0_libero; do
    extra=(); [[ $m == pi0_libero ]] && extra=(--no-e3)
    policy $M.collect --model $m --split $split --out $R/$m/$split "${extra[@]}"
  done
  analyze $M.analyze --split $split
  for m in pi05_droid pi0_droid; do policy $M.revise --model $m --split $split; done
  for m in pi05_droid pi0_droid pi0_libero; do analyze $M.probe_weights --model $m --split $split; done
  analyze $M.analyze_revisions --split $split
  analyze $M.flip_geometry --split $split
  analyze $M.plot_flip_geometry --split $split
done
analyze $M.motion_modes --out results/policy_modes/mode_commitment/r5_motion_modes
analyze $M.gripper_timing --out results/policy_modes/mode_commitment/r6_gripper_timing
