"""avoiding: pool of D3IL Avoiding workers and the task's geometry (levels, gaps, routes)."""

import os
from pathlib import Path
import pickle
import subprocess

import numpy as np

D3IL_PY = os.environ.get("D3IL_PY", str(Path.home() / "miniforge3/envs/d3il/bin/python"))
ROOT = Path(__file__).resolve().parents[3]
START = np.array([0.525, -0.28])
LEVEL_Y = np.array([-0.10, 0.08, 0.26])                         # rows of obstacles; the goal line is at y = 0.35
EDGES = ([0.5], [0.425, 0.575], [0.35, 0.5, 0.65])              # obstacle x positions per row; gaps are between / outside them
GAP_X = ([0.424, 0.587], [0.344, 0.497, 0.659], [0.280, 0.422, 0.572, 0.725])   # mean x of the demonstrations in each gap
OBST = [(x, y, 0.03 if i == 0 else 0.025) for i, y in enumerate(LEVEL_Y) for x in EDGES[i]]
STEP = 0.0125                                                    # the demonstrations' increment per step and axis (m)


def gaps(path):
    """path (T, 2) of the hand -> gap index at each of the 3 rows (x where y first reaches the row), -1 if not reached."""
    out = []
    for y, e in zip(LEVEL_Y, EDGES):
        i = np.flatnonzero(path[:, 1] >= y)
        out.append(int(np.digitize(path[i[0], 0], e)) if len(i) else -1)
    return out


class Pool:
    def __init__(self, n=20, log=None, img=320):
        env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", D3IL_IMG=str(img))
        self.log = open(log, "w") if log else subprocess.DEVNULL
        self.w = [subprocess.Popen([D3IL_PY, "-u", "-m", "experiments.multimodal_policies.avoiding.sim_worker"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=self.log, env=env) for _ in range(n)]
        self.map("setup", [()] * n)

    def __len__(self):
        return len(self.w)

    def map(self, cmd, args, idx=None):
        """One call per worker (workers idx, default the first len(args)), in parallel."""
        ws = [self.w[i] for i in (range(len(args)) if idx is None else idx)]
        for p, a in zip(ws, args):
            pickle.dump((cmd, a), p.stdin, 4)
            p.stdin.flush()
        out = []
        for p in ws:
            ok, res = pickle.load(p.stdout)
            if not ok:
                raise RuntimeError(res)
            out.append(res)
        return out

    def close(self):
        for p in self.w:
            try:
                pickle.dump(("close", ()), p.stdin, 4)
                p.stdin.flush()
            except Exception:
                pass
        for p in self.w:
            try:
                p.wait(3)
            except Exception:
                p.kill()
        if self.log is not subprocess.DEVNULL:
            self.log.close()
