#!/usr/bin/env bash
# The same measurement for the pi0.5 base model: does fine-tuning narrow what the noise can choose?
# Run run_finetuned.sh first (same frames, same noise draws).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
F=runs/policy_modes/noise_diversity/finetuned; R=runs/policy_modes/noise_diversity/base; M=experiments.policy_modes.noise_diversity
policy $M.collect --config pi05_droid --name pi05_base --checkpoint "$PI05_BASE_CHECKPOINT" --frames $F/frames.npz --out $R --batch 16
analyze $M.compare_base --base $R/pi05_base.npz --droid-root $F --out $R/report
