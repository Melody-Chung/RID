"""Calibrate LIBERO action semantics without loading pi0 or inverting noise."""

import argparse
import json
from pathlib import Path

import numpy as np

from rid.action_execution import ACTION_EXECUTION
from rid.probe import Simulator, snapshot, restore, execute
from rid.recording import _write_video


def rotation_vector(matrix):
    angle = np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1, 1))
    skew = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0],
                     matrix[1, 0] - matrix[0, 1]])
    return skew / 2 if angle < 1e-8 else skew * angle / (2 * np.sin(angle))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--checkpoint", required=True, help="Launcher compatibility only; no weights loaded")
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amplitude", type=float, default=.25)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--gripper-steps", type=int, default=30)
    p.add_argument("--max-t", type=int, default=300)
    a = p.parse_args(argv)
    if not 0 < a.amplitude <= .5 or min(a.steps, a.gripper_steps) < 1 or a.seed < 0:
        p.error("Use 0 < amplitude <= 0.5, positive steps, and nonnegative seed")
    return a


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = Simulator(a, out)
    rows = []
    try:
        env.call("episode", a.seed)
        branch_error = env.call("verify")
        before = env.call("inspect_action")
        snap = snapshot(env)
        neutral = np.array([0.] * 6 + [-1.], np.float32)
        base_obs, base_frames = execute(env, np.tile(neutral, (a.steps, 1)), True)
        base_state = env.call("inspect_action")
        for dim, name in enumerate(["x", "y", "z", "rx", "ry", "rz"]):
            for sign in [1, -1]:
                restore(env, snap)
                command = neutral.copy()
                command[dim] = sign * a.amplitude
                preview = env.call("preview_action", command)
                goal_delta = preview["goal_position"] - preview["position"]
                goal_rotation = rotation_vector(preview["goal_rotation"] @ preview["rotation"].T)
                expected = preview["scaled_action"]
                np.testing.assert_allclose(goal_delta, expected[:3], atol=1e-10)
                # A zero rotation command retains the previous orientation
                # goal. Only nonzero rotations construct a new R_delta @ R.
                if dim >= 3:
                    np.testing.assert_allclose(goal_rotation, expected[3:], atol=1e-6)
                restore(env, snap)
                obs, frames = execute(env, np.tile(command, (a.steps, 1)), True)
                state = env.call("inspect_action")
                delta = state["position"] - base_state["position"]
                rot = rotation_vector(state["rotation"] @ base_state["rotation"].T)
                rows.append(dict(name=("+" if sign > 0 else "-") + name, action=command.tolist(),
                                 goal_offset_m=goal_delta.tolist(), goal_rotation_rad=goal_rotation.tolist(),
                                 measured_delta_m=delta.tolist(), measured_rotation_rad=rot.tolist()))
                _write_video(str(out / f"{rows[-1]['name']}.gif"), [base_frames, frames])
        gaps = {}
        for command_value, label in [(-1., "open"), (0., "hold"), (1., "close")]:
            restore(env, snap)
            command = neutral.copy()
            command[-1] = command_value
            _, frames = execute(env, np.tile(command, (a.gripper_steps, 1)), True)
            state = env.call("inspect_action")
            gaps[label] = float(np.abs(state["gripper_qpos"]).sum())
            _write_video(str(out / f"gripper_{label}.gif"), [frames])
        if gaps["open"] <= gaps["close"] + .01:
            raise RuntimeError(f"Gripper open/close calibration failed: {gaps}")
        report = dict(action_execution=ACTION_EXECUTION, task=env.info["name"], branch_error=branch_error,
                      baseline=before, axis_checks=rows, gripper_gap_m=gaps,
                      amplitude=a.amplitude, steps=a.steps,
                      translation_frame="world", orientation="world-frame incremental axis-angle",
                      zero_rotation="retains the controller's previous orientation goal",
                      image_note="GIF left=neutral, right=axis probe; image left/right is camera-dependent",
                      gripper_definition={"-1": "open", "0": "hold", "+1": "close"},
                      passed=True)
        def plain(value):
            if isinstance(value, np.ndarray): return value.tolist()
            if isinstance(value, np.generic): return value.item()
            raise TypeError(type(value).__name__)
        (out / "action_calibration.json").write_text(json.dumps(report, default=plain, indent=2) + "\n")
        print("World-frame controller goal offsets and rotation axes: passed")
        print("Gripper aperture in metres:", gaps)
        for row in rows:
            print(row["name"], "goal m", np.round(row["goal_offset_m"], 5),
                  "observed m", np.round(row["measured_delta_m"], 5))
        print(f"Report and axis/gripper GIFs: {out}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
