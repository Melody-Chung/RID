"""avoiding simulator worker: D3IL Avoiding in the D3IL Python (conda env d3il, MuJoCo). The model process talks to it over
stdin / stdout with pickled (command, args) tuples; only lists, floats and bytes cross the pipe (the two Pythons have
different numpy versions).

  reset()                  -> dict(des [x, y], cur [x, y])
  steps(incs, render)      -> desired position += each increment in turn, until the episode ends:
                              dict(cur, des (n, 2), done, success, timeout, bits (D3IL's 9 route bits), img)
"""

import os
import pickle
import sys

from rid.deps import D3IL  # noqa: E402

ROOT = str(D3IL.resolve())
sys.path[:0] = [ROOT, os.path.join(ROOT, "environments", "d3il")]

import numpy as np  # noqa: E402

IMG = int(os.environ.get("D3IL_IMG", "320"))
X_LIM = (0.10, 0.95)                    # guard for the inverse kinematics; the demonstrations stay inside 0.25-0.80


class Avoiding:
    def __init__(self):
        from envs.gym_avoiding_env.gym_avoiding.envs.avoiding import ObstacleAvoidanceEnv
        self.env = ObstacleAvoidanceEnv(render=False)
        self.env.start()

    def reset(self):
        cur = self.env.reset()
        p = np.asarray(self.env.robot_state(), np.float64)
        self.z, self.des = p[2:], p[:2].copy()
        return dict(des=self.des.tolist(), cur=np.asarray(cur, np.float64)[:2].tolist())

    def steps(self, incs, render=False):
        cur, des, img, done, info = [], [], [], False, (np.zeros(9), False)
        for a in incs:
            self.des = self.des + np.asarray(a, np.float64)
            self.des[0] = min(max(self.des[0], X_LIM[0]), X_LIM[1])
            o, _, done, info = self.env.step(np.concatenate([self.des, self.z, [0, 1, 0, 0]]))
            cur.append(np.asarray(o, np.float64)[:2].tolist())
            des.append(self.des.tolist())
            if render:
                img.append(np.ascontiguousarray(self.env.bp_cam.get_image(IMG, IMG, depth=False)).astype(np.uint8).tobytes())
            if done:
                break
        return dict(cur=cur, des=des, done=bool(done), success=bool(info[1]), bits=[int(b) for b in info[0]],
                    timeout=bool(done and not info[1] and self.env.env_step_counter >= self.env.max_steps_per_episode - 1),
                    img=img, size=IMG)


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
                sim, res = Avoiding(), True
            elif cmd == "close":
                pickle.dump((True, None), out, 4)
                out.flush()
                return
            else:
                res = getattr(sim, cmd)(*args)
            pickle.dump((True, res), out, 4)
        except Exception:
            import traceback
            pickle.dump((False, traceback.format_exc()), out, 4)
        out.flush()


if __name__ == "__main__":
    serve()
