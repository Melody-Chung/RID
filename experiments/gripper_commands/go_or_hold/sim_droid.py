"""go_or_hold part B: a DROID-like robot in a LIBERO scene (runs under the LIBERO Python).

Panda + Robotiq 2F-85, joint-position deltas at 15 Hz (one step at velocity 1 = 0.05 rad, as fitted on droid_100 in runs/policy_modes/noise_diversity/finetuned/calib.json),
DROID's start posture, an external camera beside the robot and a wrist camera that sees the fingertips. 180 x 320 images, letterboxed to 224.

  MUJOCO_GL=egl python -m experiments.gripper_commands.go_or_hold.sim_droid --out DIR      (renders the views and moves each joint)
"""

import argparse
import os
from pathlib import Path

import numpy as np

HOME = np.array([0, -np.pi / 5, 0, -4 * np.pi / 5, 0, 3 * np.pi / 5, 0])
FREQ, H_IMG, W_IMG = 15, 180, 320
STEP_RAD, LEAD = 0.05, 0.15


def quat_look(pos, target, up=(0, 0, 1)):
    """MuJoCo camera quaternion (wxyz): the camera looks along -z, x to the right, y up."""
    from scipy.spatial.transform import Rotation
    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    q = Rotation.from_matrix(np.stack([x, np.cross(z, x), z], 1)).as_quat()
    return q[[3, 0, 1, 2]]


class DroidSim:
    def __init__(self, suite, task_id, seed=0, side="left"):
        import robosuite
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        cfg = robosuite.load_controller_config(default_controller="JOINT_POSITION")
        cfg.update(kp=300, output_max=0.3, output_min=-0.3, input_max=0.3, input_min=-0.3)   # the action is a joint error in rad
        robosuite.load_controller_config, keep = (lambda **_: cfg), robosuite.load_controller_config
        b = benchmark.get_benchmark_dict()[suite]()
        self.task = b.get_task(task_id)
        try:
            self.env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file),
                                          controller="JOINT_POSITION", gripper_types="Robotiq85Gripper", control_freq=FREQ, horizon=100000,
                                          camera_heights=H_IMG, camera_widths=W_IMG, camera_names=["agentview", "robot0_eye_in_hand"])
        finally:
            robosuite.load_controller_config = keep
        self.side = side
        self.env.seed(seed)

    def reset(self, seed=None, target=None):
        """LIBERO puts the objects at the same places for every seed; so the target moves by up to 4 cm in x and y and the start posture by up to 0.05 rad."""
        self.env.reset()
        sim, rob = self.env.sim, self.env.robots[0]
        rng, home = np.random.default_rng(seed), HOME.copy()
        if seed is not None:
            home += rng.uniform(-0.05, 0.05, 7)
            j = target + "_joint0"
            q = np.array(sim.data.get_joint_qpos(j))
            q[:2] += rng.uniform(-0.04, 0.04, 2)
            sim.data.set_joint_qpos(j, q)
        rob.set_robot_joint_positions(home)
        rob.controller.reset_goal() if hasattr(rob.controller, "reset_goal") else None
        base = sim.data.body_xpos[sim.model.body_name2id("robot0_link0")].copy()
        self.base = base
        c = sim.model.camera_name2id("agentview")
        s = 1 if self.side == "left" else -1
        pos = base + np.array([0.10, 0.55 * s, 0.55])
        sim.model.cam_pos[c], sim.model.cam_quat[c], sim.model.cam_fovy[c] = pos, quat_look(pos, base + np.array([0.55, -0.05 * s, 0.08])), 55
        w = sim.model.camera_name2id("robot0_eye_in_hand")
        sim.model.cam_pos[w], sim.model.cam_fovy[w] = np.array([0.07, 0.0, 0.0]), 55
        sim.forward()
        self.goal = home.copy()
        for _ in range(15):
            obs = self.step(np.zeros(8))
        return obs

    def step(self, a):
        """a: 7 joint velocities in [-1, 1] and the gripper target (0 open, 1 closed), as pi0.5-DROID gives them."""
        g = 1.0 if a[7] > 0.5 else -1.0
        q = np.asarray(self.env.robots[0]._joint_positions)
        # Follow an absolute goal, so that the delay of the controller does not eat part of every step. The goal may lead by at most LEAD rad.
        self.goal = np.clip(self.goal + STEP_RAD * np.clip(a[:7], -1, 1), q - LEAD, q + LEAD)
        self.obs, _, _, _ = self.env.step(np.concatenate([self.goal - q, [g]]))
        return self.obs

    def state(self):
        o, sim = self.obs, self.env.sim
        grip = float(np.clip(sim.data.get_joint_qpos("gripper0_finger_joint") / 0.8, 0, 1)) if "gripper0_finger_joint" in sim.model.joint_names else float("nan")
        return dict(q=np.asarray(self.env.robots[0]._joint_positions), grip=grip, hand=np.asarray(o["robot0_eef_pos"]) - self.base, front=o["agentview_image"][::-1], wrist=o["robot0_eye_in_hand_image"][::-1],
                    objects={k[:-4]: np.asarray(v) - self.base for k, v in o.items() if k.endswith("_pos") and not k.startswith("robot0")}, success=bool(self.env.check_success()))


if __name__ == "__main__":
    from PIL import Image
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--task", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    S = DroidSim(a.suite, a.task)
    S.reset()
    s = S.state()
    print(S.task.language, "base", S.base, "hand", s["hand"].round(3), "q err", np.abs(s["q"] - HOME).max().round(4), "grip", s["grip"])
    print({k: v.round(2).tolist() for k, v in s["objects"].items() if "to_robot0" not in k})
    print([j for j in S.env.sim.model.joint_names if "gripper" in j], "cams", S.env.sim.model.camera_names)
    Image.fromarray(np.concatenate([s["front"], s["wrist"]], 1)).save(a.out / "view.png")
    for j in range(7):
        q0 = S.state()["q"].copy()
        act = np.zeros(8); act[j] = 0.5
        for _ in range(8):
            S.step(act)
        d = S.state()["q"] - q0
        print("joint", j + 1, "asked 0.200 rad, got (still moving)", d[j].round(3), "others", np.abs(np.delete(d, j)).max().round(3))
        act[j] = -0.5
        for _ in range(8):
            S.step(act)
    act = np.zeros(8); act[7] = 1
    for _ in range(15):
        S.step(act)
    s = S.state()
    print("closed grip", s["grip"])
    Image.fromarray(np.concatenate([s["front"], s["wrist"]], 1)).save(a.out / "view_closed.png")
