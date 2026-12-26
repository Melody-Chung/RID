#!/usr/bin/env bash
# A planner steers pi0 through the untrained noise mapper, against the same offset added to the actions.
#   bash run.sh mapper_accuracy | planner_error | direction_words | contact_check     no VLM (scripted commands or the oracle)
#   bash run.sh v3 | n50 | four_tasks | words_task58 | planner_swap                   live VLM (docs/INSTALL.md)
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/planner_steering/vlm_planner; M=experiments.planner_steering.vlm_planner
pi0=(--planner none --steer none); noise=(--planner codex --steer noise); direct=(--planner codex --steer direct)
three() {   # three OUT_PREFIX MODULE args...: pi0 alone, noise, residual on the same start states
  local out="$1" mod="$2"; shift 2
  launch $M.$mod --out "${out}pi0"      --probe "$MAPPER" "$@" "${pi0[@]}"
  launch $M.$mod --out "${out}noise"    --probe "$MAPPER" "$@" "${noise[@]}"
  launch $M.$mod --out "${out}residual" --probe "$MAPPER" "$@" "${direct[@]}"
}
case "${1:-}" in
  mapper_accuracy)      # fixed command script, tasks 46 and 0
    SCRIPT="dx+3cm dy-2cm 8step; dz+2cm 6step; dy+4cm dz-1cm 10step; dx-2cm 5step; grip=close 6step; dx+1cm dy+1cm dz+2cm 8step; grip=open 6step; 10step; rz+10deg 8step; dy-3cm 10step; dx+2cm dz-2cm 12step"
    A=(--probe "$MAPPER" --suite libero_90 --task-ids 46,0 --episodes 2 --max-t 200 --planner scripted --steer noise --script "$SCRIPT")
    launch $M.rollout --out $R/ab_openloop "${A[@]}" --refine 0 --no-adapt
    launch $M.rollout --out $R/ab_solve    "${A[@]}" --refine 3
    launch $M.rollout --out $R/ab_solve2   "${A[@]}" --refine 5
    launch $M.rollout --out $R/ab_mean     "${A[@]}" --no-grip-latch --solve mean
    launch $M.rollout --out $R/ab_rows     "${A[@]}" --no-grip-latch --solve rows ;;
  v3)                   # task 46, 5 start states
    three $R/v3_ rollout --suite libero_90 --task-ids 46 --episodes 5 --seed 100 ;;
  n50)                  # task 46, the 45 remaining official start states, in blocks of 5
    for s in 105 110 115 120 125 130 135 140 145; do
      launch $M.rollout --out $R/n50/pi0_s$s      --probe "$MAPPER" --suite libero_90 --task-ids 46 --episodes 5 --seed $s "${pi0[@]}"
      launch $M.rollout --out $R/n50/noise_s$s    --probe "$MAPPER" --suite libero_90 --task-ids 46 --episodes 5 --seed $s "${noise[@]}"
      launch $M.rollout --out $R/n50/residual_s$s --probe "$MAPPER" --suite libero_90 --task-ids 46 --episodes 5 --seed $s "${direct[@]}"
    done
    analyze $M.analyze_n50 --out $R/n50_report ;;
  four_tasks)           # two seen and one more unseen task, 50 start states each (task 46 comes from n50)
    for s in 100 110 120 130 140; do
      three_at() { local t="$1"; shift; for a in pi0 noise residual; do
        case $a in pi0) x=("${pi0[@]}") ;; noise) x=("${noise[@]}") ;; residual) x=("${direct[@]}") ;; esac
        launch $M.rollout --out $R/tasks4/${t}_${a}_s$s --probe "$MAPPER" "$@" --max-t 400 --episodes 10 --seed $s "${x[@]}"; done; }
      three_at obj_0  --suite libero_object --task-ids 0 --seen
      three_at obj_4  --suite libero_object --task-ids 4 --seen
      three_at l90_58 --suite libero_90 --task-ids 58
    done
    analyze $M.analyze_tasks4 --out $R/tasks4_report ;;
  words_task58)         # the VLM gives a direction and a strength word, never centimetres
    three $R/q58_ qual_rollout --suite libero_90 --task-ids 58 --episodes 3 --seed 100 --max-t 400 --max-llm-calls 60 ;;
  planner_swap)         # the same runs with another planner model
    for a in noise direct; do
      L=(--planner codex --llm-model gpt-6.1-sol --steer $a); Q=(--suite libero_90 --task-ids 58 --episodes 3 --seed 100 --max-t 400 --max-llm-calls 60)
      launch $M.rollout      --out $R/sol61_v3_$a   --probe "$MAPPER" --suite libero_90 --task-ids 46 --episodes 5 --seed 100 "${L[@]}" --llm-effort low
      launch $M.qual_rollout --out $R/sol61_q58_$a  --probe "$MAPPER" "${Q[@]}" "${L[@]}" --llm-effort low
      launch $M.qual_rollout --out $R/sol61m_q58_$a --probe "$MAPPER" "${Q[@]}" "${L[@]}" --llm-effort medium
    done ;;
  planner_error)        # oracle planner with 0 / 2 / 4 cm of error
    for a in direct noise direct_soft noise_select; do
      launch $M.stress --out $R/stress_$a --probe "$MAPPER" --suite libero_90 --task-ids 46 --episodes 8 --seed 100 --max-t 300 --errors 0,2,4 --arm $a
    done ;;
  direction_words)      # oracle, direction words with 0 / 20 / 40 degrees of error
    for a in direct_q noise_q; do
      launch $M.stress --out $R/qual46_$a --probe "$MAPPER" --suite libero_90 --task-ids 46 --episodes 10 --seed 100 --max-t 300 --errors 0,20,40 --arm $a
    done ;;
  contact_check)        # oracle on drawer, stove and microwave tasks
    for t in 0 28 33 20; do
      launch $M.stress --out $R/contact_check/task$t --probe "$MAPPER" --suite libero_90 --task-ids $t --episodes 2 --seed 100 --max-t 300 --arm direct --errors 0
    done ;;
  *) sed -n '2,4p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
