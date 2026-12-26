"""avoiding data: D3IL Avoiding demonstrations -> training windows; S0 checks (replay in the simulator, route counts).

    python -m experiments.multimodal_policies.avoiding.data            # writes runs/multimodal_policies/avoiding/data/train.npz and info.json
"""

import json

import numpy as np

from experiments.multimodal_policies.avoiding.sim import EDGES, LEVEL_Y, ROOT, STEP, Pool, gaps

RAW = ROOT / "runs/multimodal_policies/avoiding/data/demos_raw.npz"
TP = 16


def load_demos():
    a = np.load(RAW)
    return [dict(des=a[k + "/des"][:, :2], cur=a[k + "/cur"][:, :2]) for k in sorted({k.split("/")[0] for k in a.files})]


def obs_of(des, cur):
    """(..., 2) desired and current position -> policy observation (..., 6), fixed scaling."""
    des, cur = np.asarray(des, np.float64), np.asarray(cur, np.float64)
    c = np.array([0.5, 0.05])
    return np.concatenate([(des - c) / [0.3, 0.4], (cur - c) / [0.3, 0.4], (des - cur) / 0.05], -1).astype(np.float32)


def windows(demos):
    """Observation at step t and the next 16 increments in units of one demonstration step (zeros after the end)."""
    O, Y = [], []
    for d in demos:
        a = np.diff(d["des"], axis=0) / STEP
        a = np.concatenate([a, np.zeros((TP, 2))])
        t = np.arange(len(d["des"]) - 1)
        O.append(obs_of(d["des"][:-1], d["cur"][:-1]))
        Y.append(a[t[:, None] + np.arange(TP)])
    return np.concatenate(O), np.concatenate(Y).astype(np.float32)


def main():
    out = RAW.parent
    demos = load_demos()
    O, Y = windows(demos)
    np.savez(out / "train.npz", O=O, Y=Y)
    pool = Pool(24)
    res = []
    for i in range(0, len(demos), 24):
        ds = demos[i:i + 24]
        pool.map("reset", [()] * len(ds))
        res += pool.map("steps", [(np.diff(d["des"], axis=0).tolist(), False) for d in ds])
    pool.close()
    g = np.array([gaps(np.array(r["cur"])) for r in res])
    route = g[:, 0] * 12 + g[:, 1] * 4 + g[:, 2]
    info = dict(demos=len(demos), windows=len(O), steps_p0_50_100=np.percentile([len(d["des"]) for d in demos], [0, 50, 100]).tolist(),
                replay_success=float(np.mean([r["success"] for r in res])), routes=int(len(set(route.tolist()))),
                per_route=np.bincount(route, minlength=24).tolist(), gap_counts=[np.bincount(g[:, k], minlength=len(e) + 1).tolist() for k, e in enumerate(EDGES)],
                levels_y=LEVEL_Y.tolist(), action_abs_max_steps=float(np.abs(Y).max()),
                clearance_cm_min=[float(100 * min(np.abs(np.array(r["cur"])[np.flatnonzero(np.array(r["cur"])[:, 1] >= y)[0], 0] - np.array(e)).min() for r in res))
                                  for y, e in zip(LEVEL_Y, EDGES)])
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
