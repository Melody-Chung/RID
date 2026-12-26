"""scene_change simulator worker (LIBERO Python): libero_goal 0 with four extra objects that are parked out of view except in condition `clutter`; pictures of
the same state under four conditions. Same wire format as core/probe.py.

Commands: setup(cfg) · episode(seed) -> obs · look(cond) -> obs of the current state, state kept · branch(cond, [actions...]) -> end poses, each from the current state, state kept
          advance(actions) -> obs (clean) · start_roll(cond) -> obs, roll(actions) -> (obs, success), end_roll(): closed loop inside cond"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rid.action_execution import libero_action
from rid.probe import receive, restore, send, snapshot

EXTRA = {"ketchup_1": ("ketchup", .11, .13), "alphabet_soup_1": ("alphabet_soup", .05, .27), "tomato_sauce_1": ("tomato_sauce", -.13, .29), "chocolate_pudding_1": ("chocolate_pudding", .20, .03)}
DIM, SIDE, CAM_MOVE, CAM_TURN = .35, np.array([0., 2., 0.]), .10, 5.0


def bddl_with_extra(path, out):
    t = Path(path).read_text()
    reg = "".join(f"""
      ({n}_region
          (:target main_table)
          (:ranges (
              ({x - .005} {y - .005} {x + .005} {y + .005})
            )
          )
      )""" for n, (_, x, y) in EXTRA.items())
    t = t.replace("(:regions", "(:regions" + reg, 1)
    t = re.sub(r"\(:objects", "(:objects\n" + "\n".join(f"    {n} - {k}" for n, (k, _, _) in EXTRA.items()), t, count=1)
    t = re.sub(r"\(:init", "(:init\n" + "\n".join(f"    (On {n} main_table_{n}_region)" for n in EXTRA), t, count=1)
    Path(out).write_text(t)
    return str(out)


def joints(model):
    m = model._model
    size = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}
    return {model.joint_id2name(j): (int(m.jnt_qposadr[j]), size[int(m.jnt_type[j])][0], int(m.jnt_dofadr[j]), size[int(m.jnt_type[j])][1]) for j in range(m.njnt)}


class Scene:
    def __init__(self, cfg):
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        cfg = SimpleNamespace(**cfg)
        suite = benchmark.get_benchmark_dict()[cfg.suite]()
        self.task = suite.get_task(cfg.task_id)
        self.init = suite.get_task_init_states(cfg.task_id)
        path = suite.get_task_bddl_file_path(cfg.task_id)
        kw = dict(camera_heights=224, camera_widths=224, horizon=cfg.max_t + 100)
        o = OffScreenRenderEnv(bddl_file_name=path, **kw)         # only for the layout of the stored initial states
        o.reset()
        self.old, self.old_nq = joints(o.sim.model), int(o.sim.model._model.nq)
        o.close()
        # LIBERO reads the problem class from the file, the scene from its name's suite: keep the file name
        d = Path(cfg.out) / "bddl"
        d.mkdir(parents=True, exist_ok=True)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl_with_extra(path, d / Path(path).name), **kw)
        self.info = dict(name=self.task.name, language=self.task.language, init_count=len(self.init))

    def episode(self, seed):
        env = self.env
        env.seed(seed)
        env.reset()
        new, v = joints(env.sim.model), np.asarray(self.init[seed % len(self.init)], np.float64)
        q, dq = env.sim.data.qpos.copy(), np.zeros(env.sim.model._model.nv)
        self.ex = {n: next(k for k in new if k.startswith(n)) for n in EXTRA}
        for name, (a, n, da, dn) in self.old.items():
            b, _, db, _ = new[name]
            q[b:b + n] = v[1 + a:1 + a + n]
            dq[db:db + dn] = v[1 + self.old_nq + da:1 + self.old_nq + da + dn]
        self.new = new
        # settle the extra objects once on the table, then park them
        obs = env.set_init_state(np.concatenate([[v[0]], q, dq]))
        for _ in range(20):
            env.step([0.] * 6 + [-1.])
        self.on_table = {n: env.sim.data.qpos[new[j][0]:new[j][0] + 7].copy() for n, j in self.ex.items()}
        env.reset()
        for i, (n, j) in enumerate(self.ex.items()):
            q[new[j][0]:new[j][0] + 7] = [3.0 + .3 * i, 3.0, .1, 1, 0, 0, 0]
        obs = env.set_init_state(np.concatenate([[v[0]], q, dq]))
        for _ in range(10):
            obs, _, _, _ = env.step([0.] * 6 + [-1.])
        self.cond = "clean"
        return obs

    # -- conditions
    def _clutter(self):
        d = self.env.sim.data
        for n, j in self.ex.items():
            a, _, da, _ = self.new[j]
            d.qpos[a:a + 7] = self.on_table[n]
            d.qvel[da:da + 6] = 0
        self.env.sim.forward()

    def _visual(self, cond):
        """Change lights / camera of the model; returns the undo function."""
        m = self.env.sim.model._model
        keep = [(x, x.copy()) for x in (m.light_diffuse, m.light_ambient, m.light_specular, m.light_pos, m.light_dir, m.cam_pos, m.cam_quat, m.vis.headlight.diffuse, m.vis.headlight.ambient, m.vis.headlight.specular)]
        if cond == "light":
            for x in (m.light_diffuse, m.light_ambient, m.light_specular, m.vis.headlight.diffuse, m.vis.headlight.ambient, m.vis.headlight.specular):
                x[:] = x * DIM
            m.light_pos[:] = m.light_pos + SIDE
            if m.nlight:
                m.light_dir[:] = m.light_dir - .5 * SIDE / np.linalg.norm(SIDE)
                m.light_dir[:] = m.light_dir / np.linalg.norm(m.light_dir, axis=1, keepdims=True)
        elif cond == "camera":
            import mujoco
            c = self.env.sim.model.camera_name2id("agentview")
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.cam_quat[c].copy())
            m.cam_pos[c] = m.cam_pos[c] + CAM_MOVE * R.reshape(3, 3)[:, 0]
            turn, out = np.array([np.cos(np.radians(CAM_TURN / 2)), 0, 0, np.sin(np.radians(CAM_TURN / 2))]), np.zeros(4)
            mujoco.mju_mulQuat(out, turn, m.cam_quat[c].copy())      # about the vertical
            m.cam_quat[c] = out

        def undo():
            for x, v in keep:
                x[:] = v
        return undo

    def _obs(self):
        self.env.sim.forward()
        return self.env.env._get_observations(force_update=True)

    def look(self, cond):
        snap = snapshot(self.env)
        if cond == "clutter":
            self._clutter()
        undo = self._visual(cond)
        obs = {k: np.array(v) for k, v in self._obs().items()}
        undo()
        restore(self.env, snap)
        return obs

    def _step(self, actions):
        obs = None
        for a in actions:
            obs, _, done, _ = self.env.step(libero_action(a).tolist())
            if done:
                break
        return obs

    def branch(self, cond, chunks):
        snap, out = snapshot(self.env), []
        cams = [n for n in self.env.env._observables if n.endswith("_image")]       # no pictures inside a branch: ~10 x faster
        for actions in chunks:
            if cond == "clutter":
                self._clutter()
            for n in cams:
                self.env.env.modify_observable(n, "enabled", False)
            obs = self._step(actions)
            out.append({k: np.array(obs[k]) for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")})
            for n in cams:
                self.env.env.modify_observable(n, "enabled", True)
            restore(self.env, snap)
        return out

    def advance(self, actions):
        return self._step(actions)

    def start_roll(self, cond):
        if cond == "clutter":
            self._clutter()
        self.undo = self._visual(cond)
        return {k: np.array(v) for k, v in self._obs().items()}

    def roll(self, actions):
        obs = self._step(actions)
        return obs, bool(self.env.check_success())

    def end_roll(self):
        self.undo()


def main():
    ch, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr
    import traceback
    s = None
    while True:
        cmd, args = receive(inp)
        if cmd == "close":
            send(ch, (True, None))
            return
        try:
            if cmd == "setup":
                s = Scene(args[0])
                r = s.info
            else:
                r = getattr(s, cmd)(*args)
            send(ch, (True, r))
        except Exception:
            send(ch, (False, traceback.format_exc()))


if __name__ == "__main__":
    main()
