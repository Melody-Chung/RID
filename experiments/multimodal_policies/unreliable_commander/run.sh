#!/usr/bin/env bash
# A commander that is sometimes wrong (a VLM reading a drawn map): is the noise interface safer than a residual?
# Needs the data of multimodal_policies/noise_skills and a VLM login (docs/INSTALL.md).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/multimodal_policies/unreliable_commander; M=experiments.multimodal_policies.unreliable_commander
for s in 0 1 2; do
  small $M.card    --name flow_s${s}_k2                                                   # the policy's own success per route
  small $M.collect --name flow_s${s}_k2
done
small_cpu $M.analyze
for s in 0 1 2; do small $M.shift_only --name flow_s${s}_k2; done                          # follow-up: shift the noise, do not replace it
small_cpu $M.analyze_shift
small $M.video --name flow_s0_k2
