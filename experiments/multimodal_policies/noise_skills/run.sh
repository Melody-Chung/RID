#!/usr/bin/env bash
# Read the noise -> route map once, store it as language-conditioned noise distributions, use them against residuals.
# Needs the policies of multimodal_policies/avoiding.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/multimodal_policies/noise_skills; M=experiments.multimodal_policies.noise_skills
for s in 0 1 2; do small $M.collect_map --name flow_s${s}_k2; done
small_cpu $M.analyze_map
for s in 0 1 2; do small $M.collect --name flow_s${s}_k2; done
small_cpu $M.analyze
small $M.video --name flow_s0_k2
