"""avoiding_pi05 (inversion) step 1 (CPU + simulator): replay the 96 demonstrations, keep image / state / following increments at the three decision points.

    python -m experiments.multimodal_policies.avoiding_pi05.demo_states --out runs/multimodal_policies/avoiding_pi05/inversion/states.npz [--limit 4]"""

import argparse
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.avoiding.data import load_demos
from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, Pool, gaps

TP, IMG = 16, 224


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=96)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--start-obs", default="runs/multimodal_policies/avoiding_pi05/routes/fixed50/obs.npz", help="avoiding_pi05's observation at the start (t = 0)")
    a = p.parse_args()
    assert not Path(a.out).exists(), f"{a.out} exists"
    s = np.load(a.start_obs)
    i0 = int(np.flatnonzero(s["t"] == 0)[0])
    demos = load_demos()[: a.limit]
    pool, R = Pool(a.workers, img=IMG), {k: [] for k in ("demo", "row", "t", "des", "cur", "act", "right", "dx", "gap", "image")}
    drift = []
    for i in range(0, len(demos), a.workers):
        ds = demos[i:i + a.workers]
        st = pool.map("reset", [()] * len(ds))
        inc = [np.diff(d["des"], axis=0) for d in ds]
        out = pool.map("steps", [(x.tolist(), True) for x in inc])
        for j, (d, x, r0, r) in enumerate(zip(ds, inc, st, out)):
            cur, des = np.vstack([r0["cur"], r["cur"]]), np.vstack([r0["des"], r["des"]])
            n = min(len(cur), len(d["cur"]))
            drift.append(100 * np.abs(cur[:n] - d["cur"][:n]).max())
            g, full = gaps(d["cur"]), np.concatenate([x, np.zeros((TP, 2))])
            for row in range(3):
                t = 0 if row == 0 else int(np.flatnonzero(d["cur"][:, 1] >= LEVEL_Y[row - 1])[0])
                tc = int(np.flatnonzero(d["cur"][:, 1] >= LEVEL_Y[row])[0])
                img = s["image"][i0] if t == 0 else np.frombuffer(r["img"][t - 1], np.uint8).reshape(IMG, IMG, 3)
                dx = 100 * (d["cur"][tc, 0] - d["cur"][t, 0])
                for k, v in dict(demo=i + j, row=row, t=t, des=des[t], cur=cur[t], act=full[t:t + TP], right=dx > 0, dx=dx, gap=g[row], image=img).items():
                    R[k].append(v)
        print(f"[avoiding_pi05] {i + len(ds)}/{len(demos)} demos, replay against record: max {max(drift):.2f} cm", flush=True)
    pool.close()
    R = {k: np.array(v) for k, v in R.items()}
    z = R["row"] == 0
    print("start: des / cur of the simulator", R["des"][z][0], R["cur"][z][0], "avoiding_pi05", s["state"][i0], "| right share per row", [round(float(R["right"][R["row"] == k].mean()), 2) for k in range(3)])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, drift_cm=np.array(drift), **R)


if __name__ == "__main__":
    main()
