"""unreliable_commander S1: what a noise push (alpha) and a residual (dx) do to the hand, measured on calibration episodes. No language model.

    python -m experiments.multimodal_policies.unreliable_commander.card --name flow_s0_k2
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.multimodal_policies.avoiding.policy import Policy
from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, Pool
from experiments.multimodal_policies.noise_skills.collect import SK, b4_direction, commands, ep
from experiments.multimodal_policies.noise_skills.rollout import COUNT, run

ALPHA, DX, OOD = (0.75, 1.5, 2.25, 3.0), (0.3, 0.6, 1.25, 2.5), 6.0      # sigma; cm per step
NEW = 700000                                                              # noise streams after the decision point (ROADMAP, section 11.1)


def steer(c, channel, v, dur, w):
    """Episode of command c with value v (sigma or cm per step) for dur = once / hold."""
    return ep(c, channel, push=w, c=float(v), protocol=dur) if channel == "alpha" else ep(c, channel, dx=float(v) / 100, protocol=dur)


def q3(v):
    v = np.array([x for x in v if np.isfinite(x)])
    return [float(x) for x in np.percentile(v, [25, 50, 75])] if len(v) else [np.nan] * 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--models", default="runs/multimodal_policies/avoiding/models")
    p.add_argument("--b4", default="runs/multimodal_policies/noise_skills/map/data")
    p.add_argument("--out", default="runs/multimodal_policies/unreliable_commander/card")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--streams", type=int, default=64)
    p.add_argument("--cal", type=int, default=16)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.name}.json").exists():
        raise SystemExit(f"{out}/{a.name}.json exists; use a new --out")
    t0 = time.monotonic()
    COUNT.update(tag="B6", name=a.name + "_card", t0=t0, total=int(a.streams * 3.75 + 18 * 6 * a.cal))
    pol, pool = Policy(Path(a.models) / f"{a.name}.pt"), Pool(a.workers)
    cal, ok = commands(pool, pol, 3000 + np.arange(a.streams), a.cal, "skill")
    w = b4_direction(Path(a.b4) / f"{a.name}.npz")
    cal = {k: [dict(c, later=NEW + c["stream"]) for c in v] for k, v in cal.items()}
    SET = [("alpha", v, d) for v in ALPHA for d in ("once", "hold")] + [("alpha", OOD, "hold")] + [("dx", v, d) for v in DX for d in ("once", "hold")]
    eps, key = [], []
    for k in SK:
        for j, c in enumerate(cal.get(k, [])):
            eps.append(ep(c, "alone"))
            key.append((k, j, None))
            for ch, v, d in SET:
                eps.append(steer(c, ch, k[1] * v, d, w))
                key.append((k, j, (ch, v, d)))
    R = run(pool, pol, eps)
    pool.close()
    base = {(k, j): r for r, (k, j, s) in zip(R, key) if s is None}
    T, steps = {}, []
    for L in range(3):
        steps.append(float(np.median([np.argmax(r["path"][r["t0"]:, 1] >= LEVEL_Y[L]) for (k, _), r in base.items() if k[0] == L and r["gaps"][L] >= 0])))
    for k in SK:
        for s in [None, *SET]:
            J = [(r, base[kk, j], cal[k][j]) for r, (kk, j, q) in zip(R, key) if kk == k and q == s]
            T["|".join([str(k[0]), str(k[1])] + (["0"] if s is None else [s[0], f"{s[1]:g}", s[2]]))] = dict(
                n=len(J), d5=q3([100 * (r["first"][:, 0].sum() - b["first"][:, 0].sum()) for r, b, _ in J]), drow=q3([100 * (r["xcross"] - b["xcross"]) for r, b, _ in J]),
                gap=float(np.mean([r["gaps"][c["L"]] == c["gap"] for r, _, c in J])), followed=float(np.mean([r["success"] and r["gaps"][c["L"]] == c["gap"] for r, _, c in J])),
                completed=float(np.mean([r["success"] for r, _, _ in J])), collided=float(np.mean([r["collided"] for r, _, _ in J])), typ=float(np.median([r["typ"] for r, _, _ in J])))
    res = dict(name=a.name + "_card", base_success=ok, episodes=COUNT["done"], seconds=time.monotonic() - t0, steps_to_row=steps, w=w.tolist(), table=T)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=1))
    print(f"[unreliable_commander] {json.dumps({k: res[k] for k in ('name', 'base_success', 'episodes', 'seconds')})}", flush=True)


if __name__ == "__main__":
    main()
