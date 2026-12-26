"""pusht data: human Push-T demos, their mirror images, side labels, the three training sets and the test states.

    python -m experiments.multimodal_policies.pusht.data --out runs/multimodal_policies/pusht/data      # S0 / S1 checks + files
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.pusht.sim import A, COG, Pool, mirror_state, mirror_xy, side_of
from rid.deps import DATA

ZARR = str(DATA / "pusht/extracted/pusht/pusht_cchi_v7_replay.zarr")
TP = 16
SETS = ("human", "both", "one-side")
ONE_SIDE = +1                                   # the side kept in `one-side`


def load_demos():
    import zarr
    r = zarr.open(ZARR, "r")
    s, a, c = r["data/state"][:].astype(np.float64), r["data/action"][:].astype(np.float64), r["data/n_contacts"][:, 0] > 0
    e = r["meta/episode_ends"][:]
    return [dict(s=s[i:j], a=a[i:j], c=c[i:j]) for i, j in zip(np.r_[0, e[:-1]], e)]


def mirror_demo(d):
    return dict(s=mirror_state(d["s"]), a=mirror_xy(d["a"]), c=d["c"])


def split(n, seed=0):
    held = np.sort(np.random.default_rng(seed).permutation(n)[: round(0.1 * n)])
    return np.setdiff1d(np.arange(n), held), held


def demo_turn(d):
    """Contact at row t happens during the step from row t, so the first approach ends at row t + 1."""
    return side_of(d["s"], d["c"][:-1], limit=None)


def training_set(name, demos, idx):
    out = []
    for i in idx:
        d = demos[i]
        if name == "human":
            out.append(d)
        elif name == "both":
            out += [d, mirror_demo(d)]
        else:
            out += [d if np.sign(demo_turn(d)[0]) == ONE_SIDE else mirror_demo(d)] * 2
    return out


def obs_of(prev, cur):
    """Two states (..., 5) -> policy observation (..., 12), bounds fixed (not fitted) so the mirror stays exact."""
    f = lambda s: np.concatenate([s[..., :4] / 256 - 1, np.cos(s[..., 4:5]), np.sin(s[..., 4:5])], -1)
    return np.concatenate([f(prev), f(cur)], -1).astype(np.float32)


def windows(demos):
    O, Y = [], []
    for d in demos:
        T = len(d["s"])
        t = np.arange(T)
        O.append(obs_of(d["s"][np.maximum(t - 1, 0)], d["s"]))
        Y.append(d["a"][np.minimum(t[:, None] + np.arange(TP), T - 1)] / 256 - 1)
    return np.concatenate(O), np.concatenate(Y).astype(np.float32)


def symmetric_states(n, seed, shift=0.0):
    """Block upright on the mirror axis, 40-120 px short of / past the goal, pusher on the axis on the wrong side of it.
    shift: px the pusher is moved off the axis."""
    rng = np.random.default_rng(seed)
    u = np.array([1.0, 1.0]) / np.sqrt(2)
    out = []
    for i in range(n):
        d = rng.uniform(40, 120)
        if i % 2 == 0:                          # block must move along +A, so the pusher starts at the stem end
            block, r = np.array([256.0, 256.0]) - d * A, rng.uniform(110, 160)
        else:                                   # block must move along -A, so the pusher starts at the bar
            block, r = np.array([256.0, 256.0]) + d * A, -rng.uniform(80, 130)
        out.append(np.r_[block + (COG + r) * A + shift * u, block, np.pi / 4])
    return np.array(out)


def random_starts(n, seed=100000):
    out = []
    for k in range(n):
        g = np.random.default_rng(seed + k)
        out.append([g.integers(50, 450), g.integers(50, 450), g.integers(100, 400), g.integers(100, 400), g.uniform(-np.pi, np.pi)])
    return np.array(out, np.float64)


def ordinary_states(demos, held, n=120):
    """(prev, cur) pairs from held-out demos, evenly spaced."""
    pairs = [(demos[i]["s"][max(t - 1, 0)], demos[i]["s"][t], i) for i in held for t in range(len(demos[i]["s"]))]
    k = np.linspace(0, len(pairs) - 1, n).round().astype(int)
    return np.array([pairs[j][0] for j in k]), np.array([pairs[j][1] for j in k]), np.array([pairs[j][2] for j in k])


def replay(pool, demos):
    """Best coverage of each demo's actions replayed from its first state."""
    T = max(len(d["a"]) for d in demos)
    pool.reset(np.array([d["s"][0] for d in demos]))
    acts = np.stack([np.concatenate([d["a"], np.repeat(d["a"][-1:], T - len(d["a"]), 0)]) for d in demos])
    S, C, K = pool.step(acts)
    best = np.array([C[i, :len(d["a"])].max() for i, d in enumerate(demos)])
    err = np.array([np.abs(S[i, :len(d["a"]) - 1, :2] - d["s"][1:, :2]).max() for i, d in enumerate(demos)])
    return best, err


def main():
    import shapely.geometry as sg
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/multimodal_policies/pusht/data")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    demos = load_demos()
    tr, held = split(len(demos))
    pool = Pool()
    b0, e0 = replay(pool, demos)
    b1, e1 = replay(pool, [mirror_demo(d) for d in demos])
    pool.close()

    def cov(s):                                 # coverage of a recorded state, by the same polygons
        V1, V2 = np.array([(-60, 30), (60, 30), (60, 0), (-60, 0)]), np.array([(-15, 30), (-15, 120), (15, 120), (15, 30)])
        f = lambda x, y, t: sg.MultiPolygon([sg.Polygon(V @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + [x, y])
                                             for V in (V1, V2)]).buffer(0)
        g = f(256, 256, np.pi / 4)
        return f(*s[2:5]).intersection(g).area / g.area
    rec = np.array([max(cov(s) for s in d["s"][-30:]) for d in demos])
    turns = np.array([demo_turn(d)[0] for d in demos])
    mt = np.array([demo_turn(mirror_demo(d))[0] for d in demos])
    q = lambda v: [round(float(x), 3) for x in np.percentile(v, [10, 50, 90])]
    info = dict(n_demos=len(demos), train=len(tr), held=len(held), steps=int(sum(len(d["s"]) for d in demos)),
                recorded_coverage_p10_50_90=q(rec), replay_coverage_p10_50_90=q(b0), mirror_replay_coverage_p10_50_90=q(b1),
                replay_pos_err_px_p10_50_90=q(e0), mirror_turn_sum_max_deg=float(np.abs(turns + mt).max()),
                human_turn_positive=int((turns > 0).sum()), human_turn_abs_ge30=int((np.abs(turns) >= 30).sum()),
                human_turn_abs_ge30_positive=int((turns >= 30).sum()))
    for name in SETS:
        ds = training_set(name, demos, tr)
        O, Y = windows(ds)
        t = np.array([demo_turn(d)[0] for d in ds])
        # later re-approaches: every contact-free stretch of >= 5 steps after the first contact, its own turn
        later = []
        for d in ds:
            c, s = d["c"], d["s"]
            hit = np.flatnonzero(c)
            i = int(hit[0]) if len(hit) else len(c)
            while i < len(c):
                if not c[i]:
                    j = i
                    while j < len(c) and not c[j]:
                        j += 1
                    if j - i >= 5:
                        later.append(side_of(s[i:j + 1], c[i:j], limit=None)[0])
                    i = j
                i += 1
        later = np.array(later)
        big = later[np.abs(later) >= 30]
        info[name] = dict(episodes=len(ds), windows=len(O), first_approach_positive=float((t > 0).mean()),
                          later_turns_ge30=len(big), later_positive=float((big > 0).mean()))
        np.savez(out / f"{name}.npz", O=O, Y=Y)
    prev, cur, ep = ordinary_states(demos, held)
    np.savez(out / "states.npz", sym=symmetric_states(40, 1), calib=symmetric_states(40, 2), rand=random_starts(50),
             ord_prev=prev, ord_cur=cur, ord_ep=ep, **{f"shift{k}": symmetric_states(40, 1, k) for k in (5, 10, 20, 40)})
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
