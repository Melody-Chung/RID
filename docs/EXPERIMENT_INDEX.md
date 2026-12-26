# Index of the original experiment numbers

The experiments were run under numbers. File names inside old raw data still carry them; everything in this repository uses the names on the right.

| Number | Name | Note |
|---|---|---|
| 0 | [noise_action_map/baseline](../experiments/noise_action_map/baseline) |  |
| 1 | [noise_action_map/flow_inversion](../experiments/noise_action_map/flow_inversion) |  |
| 2 | [noise_action_map/direction_templates](../experiments/noise_action_map/direction_templates) | elements |
| 3 | [noise_action_map/direction_templates](../experiments/noise_action_map/direction_templates) | composites |
| 4 | [noise_action_map/template_transfer](../experiments/noise_action_map/template_transfer) | open loop |
| 5 | [noise_action_map/chunk_horizon](../experiments/noise_action_map/chunk_horizon) |  |
| 6 | – | more tasks and seeds: never run, only a dry run; left out |
| 7 | – | number not used |
| 8 | [noise_action_map/row_profile](../experiments/noise_action_map/row_profile) |  |
| 9 | [noise_action_map/template_transfer](../experiments/noise_action_map/template_transfer) | closed loop |
| 10 | [planner_steering/vlm_planner](../experiments/planner_steering/vlm_planner) |  |
| 11 | [policy_modes/primitives](../experiments/policy_modes/primitives) |  |
| 12 | [language/prompt_steering](../experiments/language/prompt_steering) |  |
| 13 | [noise_action_map/jacobian](../experiments/noise_action_map/jacobian) |  |
| 14 | [language/grasp_words](../experiments/language/grasp_words) |  |
| 15 | [policy_modes/noise_diversity](../experiments/policy_modes/noise_diversity) | fine-tuned models |
| 16 | [language/noun_routing](../experiments/language/noun_routing) |  |
| 17 | [noise_action_map/droid_inversion](../experiments/noise_action_map/droid_inversion) |  |
| 18 | [gripper_commands/decision_points](../experiments/gripper_commands/decision_points) |  |
| 19 | [planner_steering/truncated_noise](../experiments/planner_steering/truncated_noise) |  |
| 20 | [gripper_commands/scripted_command](../experiments/gripper_commands/scripted_command) |  |
| 21 | [planner_steering/oracle_selection](../experiments/planner_steering/oracle_selection) |  |
| 22 | [mapper_vs_frs/frs_vs_residual](../experiments/mapper_vs_frs/frs_vs_residual) |  |
| 23 | [policy_modes/noise_diversity](../experiments/policy_modes/noise_diversity) | base model |
| 24 | – | noise types: cancelled before it ran; left out |
| 25 | [policy_modes/subtask_order](../experiments/policy_modes/subtask_order) | with the check of the two-moka-pot demonstrations |
| 26 | [multimodal_policies/avoiding_pi05](../experiments/multimodal_policies/avoiding_pi05) | routes |
| 27 | [mapper_vs_frs/retarget_rl](../experiments/mapper_vs_frs/retarget_rl) |  |
| 28 | [mapper_vs_frs/hybrid_gripper](../experiments/mapper_vs_frs/hybrid_gripper) |  |
| 29 | [mapper_vs_frs/direction_only](../experiments/mapper_vs_frs/direction_only) |  |
| 30 | [gripper_commands/vlm_command](../experiments/gripper_commands/vlm_command) | the speed part was dropped after calibration |
| 31 | [gripper_commands/go_or_hold](../experiments/gripper_commands/go_or_hold) | offline test and gate only |
| 32 | [multimodal_policies/avoiding_pi05](../experiments/multimodal_policies/avoiding_pi05) | inversion |
| 33 | [noise_action_map/scene_change](../experiments/noise_action_map/scene_change) |  |
| B1 | [policy_modes/variance_share](../experiments/policy_modes/variance_share) |  |
| B2 | [multimodal_policies/pusht](../experiments/multimodal_policies/pusht) |  |
| B3 | [multimodal_policies/avoiding](../experiments/multimodal_policies/avoiding) |  |
| B4 | [multimodal_policies/noise_skills](../experiments/multimodal_policies/noise_skills) | noise → route map |
| B5 | [multimodal_policies/noise_skills](../experiments/multimodal_policies/noise_skills) | skills |
| B6 | [multimodal_policies/unreliable_commander](../experiments/multimodal_policies/unreliable_commander) |  |
| C1 | [policy_modes/mode_commitment](../experiments/policy_modes/mode_commitment) |  |

## Merged

- `direction_templates` = 2 + 3, `template_transfer` = 4 + 9, `noise_diversity` = 15 + 23, `noise_skills` = B4 + B5, `avoiding_pi05` = 26 + 32.
- `subtask_order` also holds the check of the two-moka-pot demonstrations, which had no number.

## Left out

- Experiments 6 (never run) and 24 (cancelled), and the dropped speed part of 30.
- Smoke tests, pilot runs of B1, work journals, queue and status scripts, and the code of the talk and course materials.
