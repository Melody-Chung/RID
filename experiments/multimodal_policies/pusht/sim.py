"""pusht simulator: gym-pusht's physics without rendering, a process pool, and the side label.

State = (pusher x, pusher y, block x, block y, block angle). The goal T is its own mirror image across x + y = 512.
Turn = signed angle (deg) the pusher sweeps around the block's centre of mass before first contact; side = +1 / -1 by its
sign once |turn| >= SIDE_DEG, else 0. The mirror flips the sign.
"""

import multiprocessing as mp
import os

import numpy as np

SIDE_DEG, SIDE_STEPS, COG = 30.0, 40, 45.0      # COG: distance of the centre of mass from the block origin, along the stem
A = np.array([-1.0, 1.0]) / np.sqrt(2)          # stem direction at the goal pose = the mirror axis


def mirror_xy(p):
    p = np.asarray(p)
    return np.stack([512 - p[..., 1], 512 - p[..., 0]], -1)


def mirror_state(s):
    s = np.asarray(s, np.float64)
    return np.concatenate([mirror_xy(s[..., :2]), mirror_xy(s[..., 2:4]), (np.pi / 2 - s[..., 4:5]) % (2 * np.pi)], -1)


def cog(s):
    s = np.asarray(s)
    return s[..., 2:4] + COG * np.stack([-np.sin(s[..., 4]), np.cos(s[..., 4])], -1)


def turn(pos, centre):
    """pos (T, 2) around a fixed centre -> cumulative signed angle (deg), length T, starting at 0."""
    d = np.asarray(pos) - centre
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return np.degrees(th - th[0])


def side_of(states, contact, limit=SIDE_STEPS):
    """states (T+1, 5) incl. the start, contact (T,) bool. Returns (turn in deg, side, first contact step or None)."""
    hit = np.flatnonzero(contact[:limit] if limit else contact)
    n = int(hit[0]) + 1 if len(hit) else (min(limit, len(contact)) if limit else len(contact))
    a = float(turn(states[:n + 1, :2], cog(states[0]))[-1])
    return a, int(np.sign(a)) if abs(a) >= SIDE_DEG else 0, (int(hit[0]) if len(hit) else None)


def make_env():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from gym_pusht.envs.pusht import PushTEnv

    class Env(PushTEnv):
        def set(self, s):
            self._setup()
            self.agent.position = [float(s[0]), float(s[1])]
            self.block.angle = float(s[4])              # angle first: it rotates about the centre of mass
            self.block.position = [float(s[2]), float(s[3])]
            self.space.step(self.dt)
            return self.get_obs()
    return Env()


def _worker(conn):
    envs = []
    while True:
        cmd, x = conn.recv()
        if cmd == "close":
            return
        if cmd == "reset":
            while len(envs) < len(x):
                envs.append(dict(e=make_env()))
            for d, s in zip(envs, x):
                d["s"], d["done"], d["cov"] = np.asarray(d["e"].set(s), np.float64), False, 0.0
            conn.send(np.stack([d["s"] for d in envs[:len(x)]]) if len(x) else np.zeros((0, 5)))
        else:                                           # step: x (n, T, 2)
            n, T = x.shape[:2]
            S, C, K = np.zeros((n, T, 5)), np.zeros((n, T)), np.zeros((n, T), bool)
            for i in range(n):
                d = envs[i]
                for t in range(T):
                    if not d["done"]:                   # success (coverage > 0.95) freezes the episode
                        o, _, term, _, info = d["e"].step(np.clip(x[i, t], 0, 512).astype(np.float64))
                        d["s"], d["cov"], d["done"] = np.asarray(o, np.float64), float(info["coverage"]), bool(term)
                        K[i, t] = info["n_contacts"] > 0
                    S[i, t], C[i, t] = d["s"], d["cov"]
            conn.send((S, C, K))


class Pool:
    def __init__(self, n=16):
        ctx = mp.get_context("spawn")
        self.w = []
        for _ in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b,), daemon=True)
            p.start()
            self.w.append((p, a))

    def _split(self, x):
        return np.array_split(x, len(self.w))

    def reset(self, states):
        for (_, c), x in zip(self.w, self._split(np.asarray(states))):
            c.send(("reset", x))
        return np.concatenate([c.recv() for _, c in self.w])

    def step(self, actions):
        """actions (N, T, 2) px -> states (N, T, 5), coverage (N, T), contact (N, T)."""
        for (_, c), x in zip(self.w, self._split(np.asarray(actions))):
            c.send(("step", x))
        r = [c.recv() for _, c in self.w]
        return tuple(np.concatenate([q[k] for q in r]) for k in range(3))

    def close(self):
        for p, c in self.w:
            c.send(("close", None))
            p.join(2)
