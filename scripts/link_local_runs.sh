#!/usr/bin/env bash
# Only needed on the machine that holds the raw data of the original experiments: links every runs/<theme>/<experiment> folder of
# this repository to the numbered folder the data was collected in, so that the analyses can be re-run without copying them (12 GB).
#   bash scripts/link_local_runs.sh /path/to/old/runs
# The links are for reading. Give an analysis its own --out (e.g. runs/check/...) so that no original report is overwritten.
set -Eeuo pipefail
[[ $# -eq 1 && -d "$1" ]] || { sed -n '2,5p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
old="$(cd -- "$1" && pwd)"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
map="
noise_action_map/baseline/seen all-20261206-220150/exp0_seen
noise_action_map/baseline/unseen all-20261206-220150/exp0_unseen
noise_action_map/flow_inversion all-20261206-220150/exp1
noise_action_map/direction_templates/elements all-20261206-220150/exp2
noise_action_map/direction_templates/composites all-20261206-220150/exp3
noise_action_map/template_transfer/open_loop all-20261206-220150/exp4
noise_action_map/chunk_horizon all-20261206-220150/exp5
noise_action_map/template_transfer/open_loop_naive exp4-naive
noise_action_map/row_profile exp8
noise_action_map/template_transfer/closed_loop exp9
planner_steering/vlm_planner exp10
policy_modes/primitives exp11
language/prompt_steering exp12
noise_action_map/jacobian exp13
noise_action_map/direction_templates/elements_pi05 exp14/phase0/exp2_pi05
noise_action_map/flow_inversion/pi05_vs_pi0 exp14/phase0/gate
language/grasp_words exp14
policy_modes/noise_diversity/finetuned exp15
policy_modes/noise_diversity/base exp23
language/noun_routing exp16
noise_action_map/droid_inversion exp17
gripper_commands/decision_points exp18
planner_steering/truncated_noise exp19
gripper_commands/scripted_command exp20
planner_steering/oracle_selection exp21
mapper_vs_frs/frs_vs_residual exp22
policy_modes/subtask_order/order exp25
multimodal_policies/avoiding_pi05/routes exp26
mapper_vs_frs/retarget_rl exp27
mapper_vs_frs/hybrid_gripper exp28
mapper_vs_frs/direction_only exp29
gripper_commands/vlm_command exp30
gripper_commands/go_or_hold exp31
multimodal_policies/avoiding_pi05/inversion exp32
noise_action_map/scene_change exp33
policy_modes/variance_share exp_B1
multimodal_policies/pusht exp_B2
multimodal_policies/avoiding exp_B3
multimodal_policies/noise_skills/map exp_B4
multimodal_policies/noise_skills/skills exp_B5
multimodal_policies/unreliable_commander exp_B6
policy_modes/mode_commitment exp_C1
policy_modes/subtask_order/moka_order demo_checks/moka_order
policy_modes/subtask_order/moka_rollout demo_checks/moka_rollout
"
n=0
link() { mkdir -p "$(dirname "$2")"; [[ -L "$2" || ! -e "$2" ]] || { echo "exists, not a link: $2" >&2; return; }; ln -sfn "$1" "$2"; n=$((n + 1)); }
while read -r new src; do
  [[ -n "$new" && -e "$old/$src" ]] || continue
  if grep -q "^$new/" <<<"$map"; then                    # another data set lives below this one: link the entries one by one
    [[ -L "runs/$new" ]] && rm "runs/$new"; mkdir -p "runs/$new"
    for f in "$old/$src"/*; do link "$f" "runs/$new/$(basename "$f")"; done
  else
    link "$old/$src" "runs/$new"
  fi
done <<<"$map"
echo "$n links under runs/"
