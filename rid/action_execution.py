"""Execution convention used by the installed OpenPI LIBERO example."""

import numpy as np

ACTION_EXECUTION = "openpi_libero_passthrough_v1"


def libero_action(action):
    """Already postprocessed pi0 actions go straight to LIBERO, gripper included."""
    action = np.array(action, dtype=np.float32, copy=True)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite seven-dimensional LIBERO action")
    return action


def require_current_execution(meta):
    if meta.get("action_execution") != ACTION_EXECUTION:
        raise ValueError("Source probe uses legacy or unknown action execution (incorrect gripper remapping). "
                         "Collect a fresh probe with the corrected launcher, then pass its path with --source. "
                         "Existing results are preserved.")
