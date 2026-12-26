"""variance_share add-on (post hoc): measured hand motion for noises whose elements all look ordinary but are lined up.

    python -m experiments.policy_modes.variance_share.directed --run runs/policy_modes/variance_share/full --out runs/policy_modes/variance_share/directed.json

u = the hand direction that a box-limited noise moves most; g = gradient of the 8-step displacement along u (saved Jacobian, draw 0).
Noises, 8 fresh bases each: plain; push to 4 cm (component along g set to 4 / |g|); ordinary values with the signs lined up
(|z| of a fresh draw, sign of g); every element at +-1.5 with the sign of g.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.variance_share.common import D, MODELS, ROWS, SETS, U, Cm, draws, load_states
from experiments.policy_modes.mode_commitment.engine import Engine

NEED = 4.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/policy_modes/variance_share/full")
    p.add_argument("--out", default="runs/policy_modes/variance_share/directed.json")
    p.add_argument("--every", type=int, default=4)
    a = p.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    cm, res = Cm(), {}
    for m in ("pi05", "pi0"):
        eng = Engine(*MODELS[m], batch=32)
        H = eng.H
        P = draws()[2][:, :H].reshape(8, -1)
        for st in SETS:
            rows, states = [], load_states(st)
            for i in range(0, 120, a.every):
                f = np.load(Path(a.run) / f"{m}_{st}/s{i:03d}.npz")
                E0 = f["ord"] * f["scale"] + f["base"]
                G = np.einsum("nrk,rk,rk->kn", f["J"][0].astype(np.float32)[:, :, :3], cm.slope(E0[0]), f["scale"][:, :3])
                V = np.random.default_rng(0).standard_normal((2000, 3))
                V /= np.linalg.norm(V, axis=1, keepdims=True)
                u = V[np.abs(V @ G).sum(1).argmax()]
                g = u @ G
                n, e = np.linalg.norm(g), g / np.linalg.norm(g)
                Z = {"plain": P, "push": P - (P @ e)[:, None] * e + NEED / n * e, "signs": np.abs(P) * np.sign(g),
                     "box": np.repeat(1.5 * np.sign(g)[None], 8, 0)}
                eng.set_obs(states[i]["obs"])
                X = eng.integrate(np.concatenate(list(Z.values())).reshape(-1, H, D).astype(np.float32), 0)[:, :ROWS, :U]
                y = (cm(X * f["scale"] + f["base"]) @ u).reshape(4, 8)
                o = cm(E0) @ u
                c0 = o.mean()
                rows.append(dict(state=i, sigmas=float(NEED / n), largest_of_256=float(np.abs(o - c0).max()),
                                 typ={k: float((z ** 2).mean()) for k, z in Z.items()},
                                 move={k: float(np.median(y[j]) - c0) for j, k in enumerate(Z)},
                                 linear=dict(push=NEED, signs=float((np.abs(P) @ np.abs(g)).mean()), box=float(1.5 * np.abs(g).sum()))))
            res[f"{m}_{st}"] = rows
            q = lambda fn: np.median([fn(r) for r in rows])
            print(f"[variance_share] {m} {st} n={len(rows)} sigmas {q(lambda r: r['sigmas']):.1f} largest of 256 {q(lambda r: r['largest_of_256']):.2f} cm | " + " | ".join(
                f"{k}: move {q(lambda r: r['move'][k]):.2f} cm (linear {q(lambda r: r['linear'].get(k, 0)):.2f}) |z|^2/n {q(lambda r: r['typ'][k]):.2f} "
                f">=4cm {np.mean([r['move'][k] >= NEED for r in rows]):.2f}" for k in ("plain", "push", "signs", "box")), flush=True)
        del eng
    Path(a.out).write_text(json.dumps(res))
    print("===== DIRECTED DONE", flush=True)


if __name__ == "__main__":
    main()
