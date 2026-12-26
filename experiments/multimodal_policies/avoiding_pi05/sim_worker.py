"""D3IL Avoiding simulator worker. Runs in the D3IL Python (conda env d3il, MuJoCo 2.3.2); the model process (OpenPI
Python) talks to it over stdin / stdout with pickled (command, args) tuples, like core/probe.py does for LIBERO.

Commands
  reset()            -> dict(c_pos xy, des xy, image)       start of an episode (fixed start pose, as in D3IL)
  step(des_xy)       -> dict(c_pos, des, image, done, success, mode(9), collided)
  image()            -> current bp-cam image (H, W, 3) uint8
Run standalone for a self-test:  MUJOCO_GL=egl <d3il python> -m experiments.multimodal_policies.avoiding_pi05.sim_worker --selftest
"""

import os
import pickle
import sys

from rid.deps import D3IL  # noqa: E402

sys.path[:0] = [str((D3IL / "environments/d3il").resolve()), str(D3IL.resolve())]

import numpy as np  # noqa: E402

IMG = int(os.environ.get("D3IL_IMG", "224"))


class Avoiding:
    def __init__(self):
        from envs.gym_avoiding_env.gym_avoiding.envs.avoiding import ObstacleAvoidanceEnv
        self.env = ObstacleAvoidanceEnv(render=False)
        self.env.start()

    def image(self):
        return np.ascontiguousarray(self.env.bp_cam.get_image(IMG, IMG, depth=False)).astype(np.uint8)

    def reset(self):
        obs = self.env.reset()
        p = np.asarray(self.env.robot_state(), np.float64)
        self.fixed_z = p[2:]
        self.des = p[:2].copy()
        return dict(c_pos=np.asarray(obs, np.float64)[:2], des=self.des.copy(), image=self.image())

    def step(self, des_xy):
        self.des = np.asarray(des_xy, np.float64)[:2]
        a = np.concatenate([self.des, self.fixed_z, [0, 1, 0, 0]])
        obs, _, done, (mode, success) = self.env.step(a)
        return dict(c_pos=np.asarray(obs, np.float64)[:2], des=self.des.copy(), image=self.image(), done=bool(done),
                    success=bool(success), mode=np.asarray(mode).copy(), collided=bool(self.env.check_failure()))


def serve():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    sim = None
    while True:
        try:
            cmd, args = pickle.load(inp)
        except EOFError:
            return
        try:
            if cmd == "setup":
                sim = Avoiding()
                res = dict(img=IMG)
            elif cmd == "close":
                pickle.dump((True, None), out); out.flush()
                return
            else:
                res = getattr(sim, cmd)(*args)
            pickle.dump((True, res), out)
        except Exception:
            import traceback
            pickle.dump((False, traceback.format_exc()), out)
        out.flush()


def selftest():
    s = Avoiding()
    r = s.reset()
    print("start c_pos", r["c_pos"], "des", r["des"], "image", r["image"].shape, r["image"].dtype)
    # scripted straight run forward in y (as the demos move): should collide with the first obstacle at x = 0.5
    des = r["des"].copy()
    for t in range(200):
        des = des + np.array([0.0, 0.0125])
        x = s.step(des)
        if x["done"]:
            break
    print(f"straight run: t={t} c_pos={x['c_pos'].round(3)} done={x['done']} success={x['success']} "
          f"collided={x['collided']} mode={x['mode']}")
    import imageio
    os.makedirs("runs/multimodal_policies/avoiding_pi05/sim_check", exist_ok=True)
    imageio.imwrite("runs/multimodal_policies/avoiding_pi05/sim_check/start.png", r["image"])
    imageio.imwrite("runs/multimodal_policies/avoiding_pi05/sim_check/straight_end.png", x["image"])
    print("SELFTEST OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else serve()
